# frozen_string_literal: true

module RbTransformersRLAI
  # Trener, w którym model pisze odpowiedzi na prompty ze zbioru. Podklasa definiuje compute_loss(inputs, num_items)
  # i może dodać do partii własne tensory metodą completion_tensors.
  class GenerativeTrainer < BaseTrainer
    include RolloutMetrics

    # Ostatnie odpowiedzi.
    attr_reader :completions

    # rollout_func: zastępuje generowanie; dostaje prompty i trenera, a zwraca Hash z prompt_ids i completion_ids oraz
    # opcjonalnie env_mask, logprobs i kolumnami dla funkcji nagrody.
    def initialize(args:, rollout_func: nil, **options)
      super(args: args, **options)
      @batches = RolloutBatches.new(args, tokenizer.pad_token_id)
      @rollout = Rollout.new(self, rollout_func)
      callbacks << RolloutLogCallback.new(args.num_completions_to_print) if args.log_completions
    end

    private

    def prepare_dataset(dataset)
      unless dataset.column?(:prompt)
        raise ConfigurationError,
              "#{self.class.name.split('::').last} requires a prompt column"
      end

      dataset
    end

    def row_order(epoch)
      args.shuffle_dataset ? super : (0...train_dataset.size).to_a
    end

    # Generuje count odpowiedzi na każdy wiersz i zwraca tensory całej grupy.
    def generate(rows, count, seed)
      rows = rows.flat_map { |row| [row] * count }
      rollout = @rollout.call(rows, seed)
      record_lengths(rollout)
      tensors = @batches.tensors(rollout, rollout.completion_ids.map { |ids| skipped?(ids) })
      tensors.merge(completion_tensors(rows, rollout, count, tensors))
    end

    # Czy pominąć odpowiedź w stracie?
    def skipped?(_ids)
      false
    end

    def completion_tensors(rows, rollout, _count, _tensors)
      @completions = rows.zip(rollout.completions).map { |row, text| { prompt: row[:prompt], completion: text } }
      {}
    end

    def batched_logps(source, tensors)
      size = training? ? args.per_device_train_batch_size : args.per_device_eval_batch_size
      rows = tensors[:prompt_ids].size(0)
      parts = (0...rows).step(size).map do |first|
        slice = tensors.slice(:prompt_ids, :prompt_mask, :completion_ids, :completion_mask)
                       .transform_values { |tensor| tensor.narrow(0, first, [size, rows - first].min) }
        token_scores(source, slice).log_probs
      end
      Torch.cat(parts, 0)
    end

    def token_scores(source, inputs)
      logits, labels = completion_logits(source, inputs)
      TokenScores.new(logits, labels, temperature: args.temperature, entropy_gradient: entropy_gradient?)
    end

    # Logity ostatnich tokenów i etykiety odpowiedzi, przesunięte względem siebie jak w TokenScores.
    def completion_logits(source, inputs)
      ids = Torch.cat(inputs.values_at(:prompt_ids, :completion_ids), 1)
      mask = Torch.cat(inputs.values_at(:prompt_mask, :completion_mask), 1)
      kept = inputs[:completion_ids].size(1) + 1
      labels = ids.masked_fill(mask.eq(0), IGNORE_INDEX).narrow(1, -kept, kept)
      [source.forward(ids, attention_mask: mask, logits_to_keep: kept), labels]
    end

    def entropy_gradient?
      false
    end
  end
end
