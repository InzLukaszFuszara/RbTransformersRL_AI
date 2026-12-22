# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia ORPOTrainer.
  class ORPOConfig < TrainingConfig
    option :learning_rate, 1e-6
    option :max_length, 1024
    # Waga ilorazu szans, w pracy o ORPO oznaczona lambda.
    option :beta, 0.1
    option :disable_dropout, true

    def truncation_mode = :keep_start

    private

    def validate
      super
      require_positive(:max_length, :beta)
    end
  end
end
