# frozen_string_literal: true

module RbTransformersRLAI
  # Uczenie z par preferencji (Direct Preference Optimization).
  #
  #   data = [{ prompt: 'Niebo jest', chosen: ' niebieskie.', rejected: ' zielone.' }]
  #   DPOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: data, args: DPOConfig.new).train
  #
  # Bez ref_model modelem odniesienia jest zamrożona kopia modelu z chwili utworzenia trenera.
  class DPOTrainer < BaseTrainer
    attr_reader :ref_model

    def initialize(args: DPOConfig.new, ref_model: nil, **options)
      model, tokenizer = options.fetch_values(:model, :tokenizer)
      raise ConfigurationError, 'model and ref_model must be different objects' if ref_model.equal?(model)

      @preprocessor = DPOPreprocessor.new(tokenizer, args)
      @collator = DPOCollator.new(pad_token_id: tokenizer.pad_token_id, max_length: args.max_length,
                                  truncation_mode: args.truncation_mode, pad_to_multiple_of: args.pad_to_multiple_of)
      @losses = DPOLosses.new(args)
      super(args: args, **options)
      prepare_reference(ref_model)
    end

    # Jak w BaseTrainer; przy precompute_ref_log_probs nowy zbiór wymaga zachowanego modelu odniesienia.
    def evaluate(dataset = nil)
      return super if dataset.nil? || !args.precompute_ref_log_probs

      super(with_reference_logps(prepared(dataset, 'eval'), args.per_device_eval_batch_size))
    end

    private

    def prepare_dataset(dataset)
      @preprocessor.call(dataset)
    end

    def collate(rows)
      @collator.call(rows)
    end

    def prepare_reference(ref_model)
      @ref_model = ref_model ? Models.freeze(ref_model) : Models.create_reference_model(model)
      @ref_model.to(args.device)
      add_reference_logps if args.precompute_ref_log_probs
      return unless args.sync_ref_model

      callbacks << SyncRefModelCallback.new(@ref_model, alpha: args.ref_model_mixup_alpha,
                                                        steps: args.ref_model_sync_steps)
    end

    def add_reference_logps
      @train_dataset = with_reference_logps(train_dataset, args.per_device_train_batch_size)
      @eval_dataset &&= with_reference_logps(eval_dataset, args.per_device_eval_batch_size)
    end

    def with_reference_logps(dataset, batch_size)
      rows = dataset.each_slice(args.precompute_ref_batch_size || batch_size).flat_map do |slice|
        columns = reference_logps(collate(slice).transform_values { |tensor| tensor.to(device: args.device) })
        chosen, rejected = columns.map { |values| TensorUtils.to_flat_a(values) }
        slice.each_with_index.map do |row, index|
          row.merge(ref_chosen_logps: chosen[index], ref_rejected_logps: rejected[index])
        end
      end
      Dataset.new(rows)
    end

    def compute_loss(inputs, _num_items)
      scores = token_scores(model, inputs)
      batch = loss_batch(scores, inputs)
      record(scores, batch, inputs)
      @losses.call(batch, weights: args.use_weighting ? pair_weights(scores) : nil)
    end

    def loss_batch(scores, inputs)
      chosen, rejected = sequence_logps(scores)
      ref_chosen, ref_rejected = inputs.values_at(*DPOCollator::REFERENCE_COLUMNS)
      ref_chosen, ref_rejected = reference_logps(inputs) unless ref_chosen
      lengths = TensorUtils.halves(inputs[:completion_mask].sum([1]))
      DPOLosses::Batch.new(chosen_logps: chosen, rejected_logps: rejected, ref_chosen_logps: ref_chosen,
                           ref_rejected_logps: ref_rejected, chosen_lengths: lengths[0],
                           rejected_lengths: lengths[1], sft_loss: sft_loss(scores))
    end

    def token_scores(source, inputs)
      labels = inputs[:input_ids].masked_fill(inputs[:completion_mask].eq(0), IGNORE_INDEX)
      TokenScores.new(source.forward(inputs[:input_ids], attention_mask: inputs[:attention_mask]), labels)
    end

    def reference_logps(inputs)
      Torch::NoGradGuard.new { sequence_logps(token_scores(ref_model, inputs)) }
    end

    # Suma logarytmów prawdopodobieństw odpowiedzi: [wybrane, odrzucone].
    def sequence_logps(scores)
      token_logps = scores.log_probs
      token_logps *= length_weights(scores.mask) if args.ld_alpha
      TensorUtils.halves(token_logps.sum([1]))
    end

    # LD-DPO: tokeny ponad długość krótszej odpowiedzi z pary mają wagę ld_alpha.
    def length_weights(mask)
      shared = Torch.minimum(*TensorUtils.halves(mask.sum([1])))
      shared = Torch.cat([shared, shared], 0).unsqueeze(1)
      inside = mask.cumsum(1).le(shared).to(dtype: mask.scalar_type)
      inside + ((1 - inside) * args.ld_alpha)
    end

    def sft_loss(scores)
      log_probs, = TensorUtils.halves(scores.log_probs)
      mask, = TensorUtils.halves(scores.mask)
      log_probs.sum.neg / mask.sum.clamp(1)
    end

    # WPO: iloczyn średnich geometrycznych prawdopodobieństw obu odpowiedzi.
    def pair_weights(scores)
      aligned = (scores.log_probs.detach - scores.log_sum_sq_probs).sum([1]) / scores.mask.sum([1]).clamp(1)
      TensorUtils.halves(aligned.exp).reduce(:*)
    end

    def record(scores, batch, inputs)
      record_tokens(scores)
      record_rewards(batch)
      track_tokens(inputs[:attention_mask].sum.item)
    end

    def record_tokens(scores)
      chosen_mask, rejected_mask = TensorUtils.halves(scores.mask)
      chosen_logits, rejected_logits = TensorUtils.halves(scores.mean_logits)
      chosen_top1, = TensorUtils.halves(scores.top1)
      metrics.add('entropy' => TensorUtils.masked_mean(scores.entropy, scores.mask),
                  'mean_token_accuracy' => TensorUtils.masked_mean(chosen_top1, chosen_mask),
                  'logits/chosen' => TensorUtils.masked_mean(chosen_logits, chosen_mask),
                  'logits/rejected' => TensorUtils.masked_mean(rejected_logits, rejected_mask))
    end

    def record_rewards(batch)
      chosen = batch.chosen_logratios.detach * args.beta
      rejected = batch.rejected_logratios.detach * args.beta
      means = { 'rewards/chosen' => chosen, 'rewards/rejected' => rejected, 'rewards/margins' => chosen - rejected,
                'rewards/accuracies' => chosen.gt(rejected).to(dtype: :float32),
                'logps/chosen' => batch.chosen_logps, 'logps/rejected' => batch.rejected_logps }
      metrics.add(means.transform_values { |values| values.mean.item })
    end
  end
end
