# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia GKDTrainer. max_completion_length to w TRL max_new_tokens.
  class GKDConfig < GenerativeConfig
    option :learning_rate, 2e-5
    option :max_length, 1024
    option :max_completion_length, 128
    option :disable_dropout, true
    # Temperatura generowania. Strata używa rozkładów bez temperatury.
    option :temperature, 0.9
    # Prawdopodobieństwo, że partia dostanie odpowiedzi ucznia zamiast odpowiedzi ze zbioru.
    option :lmbda, 0.5
    # Jak w DistillationConfig.
    option :beta, 0.5
    # Pozostałe partie dostają odpowiedzi nauczyciela zamiast odpowiedzi ze zbioru.
    option :seq_kd, false

    private

    def validate
      super
      require_positive(:max_length)
      raise ConfigurationError, 'beta must be between 0 and 1' unless beta.between?(0, 1)
      raise ConfigurationError, 'lmbda must be between 0 and 1' unless lmbda.between?(0, 1)
    end
  end
end
