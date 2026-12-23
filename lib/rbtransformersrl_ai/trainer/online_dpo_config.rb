# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia OnlineDPOTrainer. Partia per_device_train_batch_size liczy prompty, a max_completion_length to w TRL
  # max_new_tokens.
  class OnlineDPOConfig < GenerativeConfig
    LOSS_TYPES = %i[sigmoid ipo].freeze

    option :learning_rate, 5e-7
    option :max_completion_length, 64
    option :temperature, 0.9
    option :disable_dropout, true
    # Liczba albo lista wartości kolejnych epok; po końcu listy zostaje ostatnia.
    option :beta, 0.1
    option :loss_type, :sigmoid
    option :reward_weights
    # Odejmowane od nagrody odpowiedzi urwanej przez limit długości.
    option :missing_eos_penalty

    # ReferenceModel nie przesuwa tu modelu odniesienia.
    def sync_ref_model = nil

    private

    def validate
      super
      @loss_type = loss_type.to_sym
      require_one_of(:loss_type, LOSS_TYPES)
      raise ConfigurationError, 'beta must be positive' unless [*beta].any? && [*beta].all?(&:positive?)
    end
  end
end
