# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia KTOTrainer.
  class KTOConfig < TrainingConfig
    LOSS_TYPES = %i[kto apo_zero_unpaired].freeze

    option :learning_rate, 1e-6
    option :disable_dropout, true
    option :max_length, 1024
    # Miesza zbiór raz, przed treningiem. Potem kolejność się nie zmienia, bo z partii powstają pary do oszacowania KL.
    option :shuffle_dataset, true
    # Liczy prawdopodobieństwa modelu odniesienia raz, przed treningiem.
    option :precompute_ref_log_probs, false
    option :precompute_ref_batch_size
    option :loss_type, :kto
    option :beta, 0.1
    # Wagi strat odpowiedzi dobrych i złych.
    option :desirable_weight, 1.0
    option :undesirable_weight, 1.0
    option :sync_ref_model, false
    option :ref_model_mixup_alpha, 0.6
    option :ref_model_sync_steps, 512

    # Czy strata używa oszacowania dywergencji KL?
    def kl?
      loss_type == :kto
    end

    private

    def validate
      super
      @loss_type = loss_type.to_sym
      require_one_of(:loss_type, LOSS_TYPES)
      require_positive(:max_length, :beta, :precompute_ref_batch_size, :ref_model_sync_steps)
      raise ConfigurationError, 'loss_type kto requires per_device_train_batch_size of at least 2' \
        if kl? && per_device_train_batch_size < 2
      raise ConfigurationError, 'sync_ref_model cannot be used with precompute_ref_log_probs' \
        if sync_ref_model && precompute_ref_log_probs
    end
  end
end
