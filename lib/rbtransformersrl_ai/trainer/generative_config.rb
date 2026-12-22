# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia wspólne dla trenerów, w których odpowiedzi do nauki pisze model.
  class GenerativeConfig < TrainingConfig
    option :learning_rate, 1e-6
    option :max_completion_length, 512
    option :shuffle_dataset, true
    option :chat_template_kwargs

    option :temperature, 1.0
    option :top_p, 1.0
    option :top_k, 0
    option :min_p
    option :repetition_penalty, 1.0

    # Argumenty Models::Sampling.
    def sampling
      { temperature: temperature, top_k: top_k, top_p: top_p, min_p: min_p, repetition_penalty: repetition_penalty }
    end

    private

    def validate
      super
      require_positive(:max_completion_length, :temperature)
      Models::Sampling.new(**sampling)
    rescue ArgumentError => e
      raise ConfigurationError, e.message
    end
  end
end
