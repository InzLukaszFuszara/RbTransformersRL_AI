# frozen_string_literal: true

module RbTransformersRLAI
  # Wspólna część GRPOTrainer i RLOOTrainer: generuje odpowiedzi, ocenia je i dzieli na partie. Podklasa definiuje:
  #
  # * advantages(scores, count, tensors) — Advantages::Result dla nagród odpowiedzi, po count na prompt,
  # * compute_loss(inputs, num_items) — strata partii odpowiedzi.
  #
  # Funkcja nagrody dostaje argumenty nazwane prompts, completions, completion_ids, trainer, log_metric i pozostałe
  # kolumny zbioru, każdą jako tablicę z jednym elementem na odpowiedź. Lambda bez **opcji dostaje tylko te, które
  # wymienia. Zwraca liczbę na odpowiedź albo nil, gdy odpowiedzi nie ocenia.
  class RolloutTrainer < BaseTrainer
    include RolloutMetrics
    include ReferenceModel

    # Ostatnie odpowiedzi z nagrodami.
    attr_reader :completions

    # reward_funcs: funkcja, SequenceClassifier, tablica albo Hash nazwa => funkcja.
    # reward_tokenizers: tokenizery modeli nagrody. rollout_func: zastępuje generowanie; dostaje prompty i trenera,
    # a zwraca Hash z prompt_ids i completion_ids oraz opcjonalnie env_mask, logprobs i kolumnami dla funkcji nagrody.
    def initialize(reward_funcs:, args:, ref_model: nil, # rubocop:disable Metrics/ParameterLists
                   reward_tokenizers: nil, rollout_func: nil, **options)
      @rewards = RewardFunctions.new(reward_funcs, tokenizer: options.fetch(:tokenizer), tokenizers: reward_tokenizers,
                                                   chat_options: args.chat_template_kwargs || {})
      @weights = args.reward_weights || ([1.0] * @rewards.names.length)
      raise ConfigurationError, 'reward_weights must have one weight per reward function' \
        if @weights.length != @rewards.names.length

      super(args: args, **options)
      @batches = RolloutBatches.new(args, tokenizer.pad_token_id)
      @rollout = Rollout.new(self, rollout_func)
      prepare_reference(ref_model) unless args.beta.zero?
    end

    private

    def prepare_dataset(dataset)
      unless dataset.column?(:prompt)
        raise ConfigurationError,
              "#{self.class.name.split('::').last} requires a prompt column"
      end

      dataset
    end

    def reset_state
      super
      @buffer = nil
    end

    # Liczba partii w epoce; niepełna grupa promptów na końcu jest pomijana.
    def steps_per_epoch
      batches_per_epoch.fdiv(args.gradient_accumulation_steps).ceil
    end

    def batches_per_epoch
      groups = train_dataset.size / args.prompts_per_generation
      raise ConfigurationError, "The train dataset must have at least #{args.prompts_per_generation} prompts" \
        if groups.zero?

      groups * args.generate_every
    end

    # Każda grupa promptów powtarza się w tylu kolejnych partiach, ile korzysta z tych samych odpowiedzi.
    def epoch_steps(epoch)
      groups = row_order(epoch).each_slice(args.prompts_per_generation)
      repeated = groups.flat_map { |group| [group] * args.generate_every }
      repeated.first(batches_per_epoch).each_slice(args.gradient_accumulation_steps).to_a
    end

    def row_order(epoch)
      rows = (0...train_dataset.size).to_a
      args.shuffle_dataset ? rows.shuffle(random: Random.new(args.seed + epoch)) : rows
    end

    def evaluation_batches(dataset)
      unless (args.per_device_eval_batch_size % args.num_generations_eval).zero?
        raise ConfigurationError, 'per_device_eval_batch_size must be divisible by num_generations_eval'
      end

      (0...dataset.size).each_slice(args.per_device_eval_batch_size / args.num_generations_eval)
    end

    # W treningu zwraca kolejną część zapamiętanych odpowiedzi, a co generate_every partii tworzy nowe.
    def batch(dataset, indices)
      rows = indices.map { |index| dataset[index] }
      return generate(rows, args.num_generations_eval) unless training?

      @position = finished_batches unless @buffer
      refill(rows)
      part = @position % args.steps_per_generation
      @position += 1
      @buffer[part]
    end

    def refill(rows)
      return unless @buffer.nil? || (@position % args.generate_every).zero?

      @buffer = @batches.split(generate(rows, args.num_generations), @position)
    end

    # Liczba partii przed bieżącym krokiem. Ostatni krok epoki może mieć ich mniej niż gradient_accumulation_steps.
    def finished_batches
      epochs, steps = global_step.divmod(steps_per_epoch)
      (epochs * batches_per_epoch) + (steps * args.gradient_accumulation_steps)
    end

    # Generuje odpowiedzi, ocenia je i zwraca tensory całej grupy.
    def generate(rows, count)
      rows = rows.flat_map { |row| [row] * count }
      rollout = @rollout.call(rows, args.seed + (@position || 0))
      record_lengths(rollout)
      skipped = rollout.completion_ids.map { |ids| args.mask_truncated_completions && @rollout.truncated?(ids) }
      tensors = @batches.tensors(rollout, skipped)
      tensors.merge!(reference_values(tensors))
      tensors.merge(advantages: score(rows, rollout, count, tensors))
    end

    # Prawdopodobieństwa sprzed treningu na tych odpowiedziach i prawdopodobieństwa modelu odniesienia.
    def reference_values(tensors)
      values = {}
      Torch::NoGradGuard.new do
        values[:old_logps] = batched_logps(model, tensors) if needs_old_logps?
        values[:ref_logps] = batched_logps(ref_model, tensors) if ref_model
      end
      values
    end

    # Bez zmiany wag między generowaniem a stratą iloraz prawdopodobieństw wynosi 1 i nie trzeba go liczyć osobno.
    def needs_old_logps?
      training? && !(args.gradient_accumulation_steps % args.generate_every).zero?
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
      ids = Torch.cat(inputs.values_at(:prompt_ids, :completion_ids), 1)
      mask = Torch.cat(inputs.values_at(:prompt_mask, :completion_mask), 1)
      kept = inputs[:completion_ids].size(1) + 1
      labels = ids.masked_fill(mask.eq(0), IGNORE_INDEX).narrow(1, -kept, kept)
      logits = source.forward(ids, attention_mask: mask, logits_to_keep: kept)
      TokenScores.new(logits, labels, temperature: args.temperature, entropy_gradient: entropy_gradient?)
    end

    def score(rows, rollout, count, tensors)
      scores = @rewards.call(**reward_arguments(rows, rollout))
      warn 'Every reward function returned nil for some completions; they are skipped' if scores.any?(&:none?)
      result = advantages(scores, count, tensors)
      record_rewards(scores, result)
      @completions = remember(rows, rollout, scores, result)
      Torch.tensor(result.advantages, dtype: :float32, device: args.device).unsqueeze(1)
    end

    def entropy_gradient?
      false
    end

    def reward_arguments(rows, rollout)
      columns = rows.first.keys - %i[prompt completion completion_ids]
      { **columns.to_h { |name| [name, rows.map { |row| row[name] }] }, **rollout.extra,
        prompts: rows.map { |row| row[:prompt] }, completions: rollout.completions,
        completion_ids: rollout.completion_ids, trainer: self,
        log_metric: ->(name, value) { metrics.add(name => value) } }
    end
  end
end
