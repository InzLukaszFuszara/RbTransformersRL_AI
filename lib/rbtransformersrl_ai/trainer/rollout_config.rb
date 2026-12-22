# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia wspólne dla GRPOConfig i RLOOConfig. Partia per_device_train_batch_size liczy odpowiedzi, a nie prompty.
  class RolloutConfig < TrainingConfig
    option :learning_rate, 1e-6
    # Liczba odpowiedzi na każdy prompt w treningu i ewaluacji.
    option :num_generations, 2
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
    # Górna granica ilorazu prawdopodobieństw, domyślnie epsilon.
    option :epsilon_high
    option :reward_weights
    # Pomija w stracie odpowiedzi bez tokenu końca.
    option :mask_truncated_completions, false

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
      @epsilon_high ||= default_epsilon_high
      @num_generations_eval = num_generations_eval || num_generations
      require_positive(:num_generations, :num_generations_eval, :max_completion_length, :num_iterations, :temperature,
                       :epsilon, :epsilon_high, :ref_model_sync_steps, :generation_batch_size, :steps_per_generation)
      check_options
      plan_generation
    end

    def default_epsilon_high
      epsilon
    end

    def check_options
      raise ConfigurationError, 'num_generations must be at least 2' if num_generations < 2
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
