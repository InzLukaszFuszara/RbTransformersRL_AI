# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia GRPOTrainer.
  class GRPOConfig < RolloutConfig
    LOSS_TYPES = %i[grpo bnpo dr_grpo dapo cispo sapo luspo vespo].freeze

    # Liczba odpowiedzi na każdy prompt.
    option :num_generations, 8

    # Górna granica ilorazu prawdopodobieństw, domyślnie epsilon, a dla cispo 5.0.
    option :epsilon_high
    # Dodatkowe górne ograniczenie ilorazu.
    option :delta
    option :loss_type, :dapo
    option :importance_sampling_level, :token
    option :sapo_temperature_pos, 1.0
    option :sapo_temperature_neg, 1.05
    option :vespo_k_pos, 2.0
    option :vespo_lambda_pos, 3.0
    option :vespo_k_neg, 3.0
    option :vespo_lambda_neg, 2.0
    option :use_bias_correction_kl, true
    # Pomija odpowiedzi z ujemną przewagą, od których model oddalił się bardziej niż o ten próg KL.
    option :off_policy_mask_threshold

    # sum_then_normalize albo normalize_then_sum, gdy funkcji nagrody jest kilka.
    option :multi_objective_aggregation, :sum_then_normalize
    # Dzielenie przewag przez odchylenie standardowe: group, batch albo none.
    option :scale_rewards, :group

    # Trenuje tylko tę część tokenów, które mają największą entropię.
    option :top_entropy_quantile, 1.0
    option :entropy_coef, 0.0
    # Zmienia entropy_coef co krok o entropy_coef_delta tak, aby entropia nie spadła poniżej entropy_target.
    option :use_adaptive_entropy, false
    option :entropy_coef_min, 0.0
    option :entropy_coef_max, 1.0
    option :entropy_coef_delta, 0.005
    option :entropy_target, 0.2

    private

    def validate
      %i[loss_type importance_sampling_level multi_objective_aggregation scale_rewards].each do |name|
        instance_variable_set(:"@#{name}", public_send(name).to_sym)
      end
      super
      require_positive(:delta, :sapo_temperature_pos, :sapo_temperature_neg)
      require_one_of(:loss_type, LOSS_TYPES)
      require_one_of(:importance_sampling_level, %i[token sequence])
      require_one_of(:multi_objective_aggregation, %i[sum_then_normalize normalize_then_sum])
      require_one_of(:scale_rewards, %i[group batch none])
    end

    def default_epsilon_high
      loss_type == :cispo ? 5.0 : epsilon
    end

    def check_options
      super
      raise ConfigurationError, 'top_entropy_quantile must be in (0.0, 1.0]' \
        unless top_entropy_quantile.positive? && top_entropy_quantile <= 1.0
    end
  end
end
