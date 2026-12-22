# frozen_string_literal: true

module RbTransformersRLAI
  # Nagrody za odpowiedzi modelu.
  #
  # Funkcja nagrody dostaje argumenty nazwane prompts, completions, completion_ids, trainer, log_metric i pozostałe
  # kolumny zbioru, każdą jako tablicę z jednym elementem na odpowiedź. Lambda bez **opcji dostaje tylko te, które
  # wymienia. Zwraca liczbę na odpowiedź albo nil, gdy odpowiedzi nie ocenia.
  module Rewarded
    private

    # reward_funcs: funkcja, SequenceClassifier, tablica albo Hash nazwa => funkcja.
    def prepare_rewards(reward_funcs, args, tokenizer, tokenizers)
      @rewards = RewardFunctions.new(reward_funcs, tokenizer: tokenizer, tokenizers: tokenizers,
                                                   chat_options: args.chat_template_kwargs || {})
      @weights = args.reward_weights || ([1.0] * @rewards.names.length)
      raise ConfigurationError, 'reward_weights must have one weight per reward function' \
        if @weights.length != @rewards.names.length
    end

    # Tablica nagród każdej odpowiedzi, po jednej na funkcję.
    def reward_scores(rows, rollout)
      scores = @rewards.call(**reward_arguments(rows, rollout))
      warn 'Every reward function returned nil for some completions; they are skipped' if scores.any?(&:none?)
      scores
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
