# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia GRPOTrainer. Partia per_device_train_batch_size liczy odpowiedzi, a nie prompty.
  class GRPOConfig < TrainingConfig
    LOSS_TYPES = %i[grpo bnpo dr_grpo dapo cispo sapo luspo vespo].freeze

    option :learning_rate, 1e-6
    # Liczba odpowiedzi na każdy prompt w treningu i ewaluacji.
    option :num_generations, 8
    option :num_generations_eval
    option :max_completion_length, 512
    option :shuffle_dataset, true
    option :chat_template_kwargs
    # Liczba odpowiedzi generowanych naraz albo liczba partii, na które się dzielą. Podaj najwyżej jedno.
    option :generation_batch_size
    option :steps_per_generation

    option :temperature, 1.0
    option :top_p, 1.0
    option :top_k, 0
    option :min_p
    option :repetition_penalty, 1.0

    # Waga dywergencji KL od modelu odniesienia. Zero wyłącza model odniesienia.
    option :beta, 0.0
    # Ile razy trenować na tych samych odpowiedziach.
    option :num_iterations, 1
    option :epsilon, 0.2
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

    option :reward_weights
    # sum_then_normalize albo normalize_then_sum, gdy funkcji nagrody jest kilka.
    option :multi_objective_aggregation, :sum_then_normalize
    # Dzielenie przewag przez odchylenie standardowe: group, batch albo none.
    option :scale_rewards, :group
    # Pomija w stracie odpowiedzi bez tokenu końca.
    option :mask_truncated_completions, false

    # Trenuje tylko tę część tokenów, które mają największą entropię.
    option :top_entropy_quantile, 1.0
    option :entropy_coef, 0.0
    # Zmienia entropy_coef co krok o entropy_coef_delta tak, aby entropia nie spadła poniżej entropy_target.
    option :use_adaptive_entropy, false
    option :entropy_coef_min, 0.0
    option :entropy_coef_max, 1.0
    option :entropy_coef_delta, 0.005
    option :entropy_target, 0.2

    option :sync_ref_model, false
    option :ref_model_mixup_alpha, 0.6
    option :ref_model_sync_steps, 512

    # Co ile partii powstają nowe odpowiedzi.
    def generate_every
      steps_per_generation * num_iterations
    end

    # Liczba promptów w jednym generowaniu.
    def prompts_per_generation
      generation_batch_size / num_generations
    end

    # Argumenty Models::Sampling.
    def sampling
      { temperature: temperature, top_k: top_k, top_p: top_p, min_p: min_p, repetition_penalty: repetition_penalty }
    end

    private

    def validate
      super
      normalize
      require_positive(:num_generations, :num_generations_eval, :max_completion_length, :num_iterations, :temperature,
                       :epsilon, :epsilon_high, :delta, :ref_model_sync_steps, :generation_batch_size,
                       :steps_per_generation, :sapo_temperature_pos, :sapo_temperature_neg)
      require_one_of(:loss_type, LOSS_TYPES)
      require_one_of(:importance_sampling_level, %i[token sequence])
      require_one_of(:multi_objective_aggregation, %i[sum_then_normalize normalize_then_sum])
      require_one_of(:scale_rewards, %i[group batch none])
      check_options
      plan_generation
    end

    def normalize
      %i[loss_type importance_sampling_level multi_objective_aggregation scale_rewards].each do |name|
        instance_variable_set(:"@#{name}", public_send(name).to_sym)
      end
      @epsilon_high ||= loss_type == :cispo ? 5.0 : epsilon
      @num_generations_eval = num_generations_eval || num_generations
    end

    def check_options
      raise ConfigurationError, 'num_generations must be at least 2' if num_generations < 2
      raise ConfigurationError, 'top_entropy_quantile must be in (0.0, 1.0]' \
        unless top_entropy_quantile.positive? && top_entropy_quantile <= 1.0
      raise ConfigurationError, 'sync_ref_model requires a non-zero beta' if sync_ref_model && beta.zero?

      Models::Sampling.new(**sampling)
    rescue ArgumentError => e
      raise ConfigurationError, e.message
    end

    def plan_generation
      raise ConfigurationError, 'Use either generation_batch_size or steps_per_generation' \
        if generation_batch_size && steps_per_generation

      @steps_per_generation ||= (generation_batch_size || (per_device_train_batch_size * gradient_accumulation_steps))
                                .fdiv(per_device_train_batch_size)
      @generation_batch_size ||= per_device_train_batch_size * steps_per_generation.to_i
      check_batches
      @steps_per_generation = steps_per_generation.to_i
    end

    def check_batches
      raise ConfigurationError, 'generation_batch_size must be divisible by per_device_train_batch_size' \
        unless (steps_per_generation % 1).zero?
      return if (generation_batch_size % num_generations).zero?

      raise ConfigurationError, "generation_batch_size (#{generation_batch_size}) must be divisible by " \
                                "num_generations (#{num_generations})"
    end
  end
end
