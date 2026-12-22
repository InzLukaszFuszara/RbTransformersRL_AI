# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia DPOTrainer.
  class DPOConfig < TrainingConfig
    LOSS_TYPES = %i[sigmoid hinge ipo exo_pair nca_pair robust bco_pair sppo_hard aot aot_unpaired apo_zero apo_down
                    discopop sft sigmoid_norm udpo].freeze
    F_DIVERGENCES = %i[reverse_kl forward_kl js_divergence alpha_divergence].freeze
    # Straty zbudowane na różnicy nagród, zgodne z innymi f-dywergencjami.
    F_DIVERGENCE_LOSSES = %i[sigmoid sigmoid_norm hinge ipo exo_pair robust discopop sft udpo].freeze

    option :learning_rate, 1e-6
    option :disable_dropout, true
    option :max_length, 1024
    option :truncation_mode, :keep_start
    # Liczy prawdopodobieństwa modelu odniesienia raz, przed treningiem.
    option :precompute_ref_log_probs, false
    option :precompute_ref_batch_size
    # Nazwa straty albo lista strat sumowanych z wagami loss_weights.
    option :loss_type, [:sigmoid].freeze
    option :loss_weights
    # Waga tokenów ponad wspólną długość odpowiedzi (LD-DPO).
    option :ld_alpha
    option :f_divergence_type, :reverse_kl
    option :f_alpha_divergence_coef, 0.5
    option :label_smoothing, 0.0
    option :beta, 0.1
    # Wagi par z prawdopodobieństwa odpowiedzi (WPO).
    option :use_weighting, false
    option :discopop_tau, 0.05
    # Okresowe mieszanie modelu odniesienia z trenowanym (TR-DPO).
    option :sync_ref_model, false
    option :ref_model_mixup_alpha, 0.6
    option :ref_model_sync_steps, 512

    private

    def validate
      super
      normalize
      require_positive(:max_length, :beta, :precompute_ref_batch_size, :ref_model_sync_steps, :discopop_tau)
      require_one_of(:truncation_mode, %i[keep_start keep_end])
      require_one_of(:f_divergence_type, F_DIVERGENCES)
      check_losses
      check_divergence
      check_smoothing
      check_options
    end

    def normalize
      @loss_type = Array(loss_type).map(&:to_sym)
      @loss_weights ||= [1.0] * loss_type.length
      @truncation_mode = truncation_mode.to_sym
      @f_divergence_type = f_divergence_type.to_sym
    end

    def check_losses
      unknown = loss_type - LOSS_TYPES
      raise ConfigurationError, "Unknown loss_type: #{unknown.join(', ')}" unless unknown.empty?
      raise ConfigurationError, 'loss_type must not be empty' if loss_type.empty?
      raise ConfigurationError, 'loss_weights must have one weight per loss_type' \
        unless loss_weights.length == loss_type.length
    end

    def check_divergence
      unsupported = loss_type - F_DIVERGENCE_LOSSES
      return if f_divergence_type == :reverse_kl || unsupported.empty?

      raise ConfigurationError, "f_divergence_type #{f_divergence_type} does not support: #{unsupported.join(', ')}"
    end

    def check_smoothing
      raise ConfigurationError, 'label_smoothing must be in [0.0, 0.5) for robust and udpo' \
        if loss_type.intersect?(%i[robust udpo]) && !(0.0...0.5).cover?(label_smoothing)
      raise ConfigurationError, 'label_smoothing must be in (0.0, 1.0) for exo_pair, e.g. 1e-3' \
        if loss_type.include?(:exo_pair) && !(label_smoothing.positive? && label_smoothing < 1.0)
    end

    def check_options
      raise ConfigurationError, 'ld_alpha must be in [0.0, 1.0]' if ld_alpha && !ld_alpha.between?(0.0, 1.0)
      raise ConfigurationError, 'use_weighting does not support aot and aot_unpaired' \
        if use_weighting && loss_type.intersect?(%i[aot aot_unpaired])
      raise ConfigurationError, 'sync_ref_model cannot be used with precompute_ref_log_probs' \
        if sync_ref_model && precompute_ref_log_probs
    end
  end
end
