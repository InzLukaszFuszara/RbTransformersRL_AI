# frozen_string_literal: true

module RbTransformersRLAI
  # Wspólna część ORPOTrainer i CPOTrainer: uczenie z par chosen i rejected bez modelu odniesienia.
  # Podklasa definiuje pair_loss(scores, inputs).
  class PairTrainer < BaseTrainer
    def initialize(args:, **options)
      tokenizer = options.fetch(:tokenizer)
      @preprocessor = DPOPreprocessor.new(tokenizer, args)
      @collator = DPOCollator.new(pad_token_id: tokenizer.pad_token_id, max_length: args.max_length,
                                  pad_to_multiple_of: args.pad_to_multiple_of)
      super
    end

    private

    def prepare_dataset(dataset)
      @preprocessor.call(dataset)
    end

    def collate(rows)
      @collator.call(rows)
    end

    def compute_loss(inputs, _num_items)
      logits = model.forward(inputs[:input_ids], attention_mask: inputs[:attention_mask])
      labels = inputs[:input_ids].masked_fill(inputs[:completion_mask].eq(0), IGNORE_INDEX)
      track_tokens(inputs[:attention_mask].sum.item)
      scores = TokenScores.new(logits, labels)
      record_logits(scores)
      pair_loss(scores, inputs, logits)
    end

    # Logarytmy prawdopodobieństw odpowiedzi [wybrane, odrzucone]: sumy albo średnie na token.
    def sequence_logps(scores, average:)
      sums = scores.log_probs.sum([1])
      TensorUtils.halves(average ? sums / scores.mask.sum([1]).clamp(1) : sums)
    end

    def record_logits(scores)
      TensorUtils.halves(scores.mean_logits).zip(TensorUtils.halves(scores.mask),
                                                 %w[chosen rejected]) do |sum, mask, name|
        metrics.add("logits/#{name}": TensorUtils.masked_mean(sum, mask))
      end
    end

    # rewards i logps: pary tensorów [wybrane, odrzucone].
    def record_pairs(rewards, logps, nll_loss)
      chosen, rejected = rewards.map(&:detach)
      means = { 'rewards/chosen': chosen, 'rewards/rejected': rejected, 'rewards/margins': chosen - rejected,
                'rewards/accuracies': chosen.gt(rejected).to(dtype: :float32),
                'logps/chosen': logps.first, 'logps/rejected': logps.last, nll_loss: nll_loss }
      metrics.add(means.transform_values { |values| values.mean.item })
    end
  end
end
