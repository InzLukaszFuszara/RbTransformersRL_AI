# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia RewardTrainer.
  class RewardConfig < TrainingConfig
    option :learning_rate, 1e-4
    option :disable_dropout, true
    # Pary z dłuższą odpowiedzią są pomijane.
    option :max_length, 1024
    # Współczynnik kary za średnią nagrodę daleką od zera.
    option :center_rewards_coefficient

    private

    def validate
      super
      require_positive(:max_length)
    end
  end
end
