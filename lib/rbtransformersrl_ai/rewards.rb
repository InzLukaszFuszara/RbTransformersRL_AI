# frozen_string_literal: true

module RbTransformersRLAI
  # Gotowe funkcje nagrody dla GRPOTrainer. Funkcja nagrody dostaje argumenty nazwane prompts, completions,
  # completion_ids i kolumny zbioru, a zwraca jedną liczbę lub nil dla każdej odpowiedzi.
  module Rewards
    module_function

    # 1.0, gdy odpowiedź ma tok rozumowania między jednym <think> i </think>, w przeciwnym razie 0.0.
    #
    #   GRPOTrainer.new(reward_funcs: Rewards.method(:think_format_reward), ...)
    def think_format_reward(completions:, **)
      completions.map do |completion|
        text = completion.is_a?(String) ? completion : completion.first[:content]
        text.match?(%r{\A<think>(?!.*<think>).*?</think>}m) ? 1.0 : 0.0
      end
    end

    # Kara za powtarzające się n-gramy tokenów: udział powtórzeń razy max_penalty.
    def get_repetition_penalty_reward(ngram_size: 3, max_penalty: -1.0)
      raise ArgumentError, 'max_penalty must not be positive' if max_penalty.positive?

      RepetitionPenalty.new(ngram_size, max_penalty)
    end

    # Kara rosnąca do -1 na ostatnich soft_punish_cache tokenach przed max_completion_len (DAPO).
    def get_soft_overlong_punishment(max_completion_len:, soft_punish_cache:)
      SoftOverlongPunishment.new(max_completion_len, soft_punish_cache)
    end

    # Patrz Rewards.get_repetition_penalty_reward.
    RepetitionPenalty = Struct.new(:ngram_size, :max_penalty) do
      def name
        'repetition_penalty_reward'
      end

      def call(completion_ids:, **)
        completion_ids.map do |ids|
          ngrams = ids.each_cons(ngram_size).to_a
          ngrams.empty? ? 0.0 : (1 - ngrams.uniq.length.fdiv(ngrams.length)) * max_penalty
        end
      end
    end

    # Patrz Rewards.get_soft_overlong_punishment.
    SoftOverlongPunishment = Struct.new(:max_completion_len, :soft_punish_cache) do
      def name
        'soft_overlong_punishment_reward'
      end

      def call(completion_ids:, **)
        completion_ids.map do |ids|
          excess = ids.length - (max_completion_len - soft_punish_cache)
          next 0.0 if excess <= 0

          excess > soft_punish_cache ? -1.0 : -excess.fdiv(soft_punish_cache)
        end
      end
    end
  end
end
