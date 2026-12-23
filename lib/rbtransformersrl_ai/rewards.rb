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
      texts(completions).map { |text| text.match?(%r{\A<think>(?!.*<think>).*?</think>}m) ? 1.0 : 0.0 }
    end

    # 1.0, gdy wynik odpowiedzi zgadza się z kolumną solution, w przeciwnym razie 0.0. Wynik odpowiedzi musi stać
    # w \boxed{} albo w LaTeX po słowie "answer". nil, gdy rozwiązanie nie zawiera wyniku. Reguły: MathAnswer.
    def accuracy_reward(completions:, solution:, **)
      texts(completions).zip(solution).map { |text, expected| grade(expected, text) }
    end

    # Jak accuracy_reward, ale ocenia tylko tekst po toku rozumowania. Nieskończone rozumowanie daje 0.0.
    def reasoning_accuracy_reward(completions:, solution:, reasoning_delimiters: ['</think>'], **)
      texts(completions).zip(solution).map do |text, expected|
        delimiter = reasoning_delimiters.find { |candidate| text.include?(candidate) }
        delimiter ? grade(expected, text.split(delimiter, -1).last) : 0.0
      end
    end

    # accuracy_reward zależne od długości: krótka poprawna odpowiedź dostaje max_value_correct, a krótka błędna
    # min_value_wrong. Od max_len tokenów wartości to min_value_correct i max_value_wrong.
    def get_cosine_scaled_reward(max_len:, min_value_wrong: -1.0, max_value_wrong: -0.5, min_value_correct: 0.5,
                                 max_value_correct: 1.0)
      CosineScaledReward.new(max_len, [max_value_wrong, min_value_wrong], [min_value_correct, max_value_correct])
    end

    def texts(completions)
      completions.map { |completion| completion.is_a?(String) ? completion : completion.first[:content] }
    end

    def grade(solution, text)
      gold = MathAnswer.parse_solution(solution)
      return unless gold

      MathAnswer.equal?(gold, MathAnswer.parse_answer(text)) ? 1.0 : 0.0
    end
    private_class_method :texts, :grade

    # Kara za powtarzające się n-gramy tokenów: udział powtórzeń razy max_penalty.
    def get_repetition_penalty_reward(ngram_size: 3, max_penalty: -1.0)
      raise ArgumentError, 'max_penalty must not be positive' if max_penalty.positive?

      RepetitionPenalty.new(ngram_size, max_penalty)
    end

    # Kara rosnąca do -1 na ostatnich soft_punish_cache tokenach przed max_completion_len (DAPO).
    def get_soft_overlong_punishment(max_completion_len:, soft_punish_cache:)
      SoftOverlongPunishment.new(max_completion_len, soft_punish_cache)
    end

    # Patrz Rewards.get_cosine_scaled_reward. wrong i correct: [wartość dla długich, wartość dla krótkich].
    CosineScaledReward = Struct.new(:max_len, :wrong, :correct) do
      def name
        'cosine_scaled_reward'
      end

      def call(completions:, solution:, completion_ids:, **)
        rewards = Rewards.accuracy_reward(completions: completions, solution: solution)
        rewards.zip(completion_ids).map do |reward, ids|
          next unless reward

          long, short = reward.zero? ? wrong : correct
          progress = [ids.length.fdiv(max_len), 1.0].min
          long + (0.5 * (short - long) * (1 + ::Math.cos(progress * ::Math::PI)))
        end
      end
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
