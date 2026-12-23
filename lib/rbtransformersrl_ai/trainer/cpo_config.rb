# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia CPOTrainer.
  class CPOConfig < TrainingConfig
    LOSS_TYPES = %i[sigmoid hinge ipo simpo alphapo].freeze

    option :learning_rate, 1e-6
    option :max_length, 1024
    option :beta, 0.1
    option :label_smoothing, 0.0
    # simpo to SimPO, a alphapo to simpo bez straty dostrajania (cpo_alpha: 0).
    option :loss_type, :sigmoid
    option :disable_dropout, true
    # Waga zwykłej straty dostrajania na wybranych odpowiedziach.
    option :cpo_alpha, 1.0
    # Docelowa różnica nagród w simpo.
    option :simpo_gamma, 0.5
    # AlphaPO: nagrodą jest (1 - p^(-alpha)) / alpha zamiast logarytmu p.
    option :alpha, 0.0

    def truncation_mode = :keep_start

    private

    def validate
      super
      @loss_type = loss_type.to_sym
      require_one_of(:loss_type, LOSS_TYPES)
      require_positive(:max_length, :beta)
      return unless loss_type == :alphapo

      @loss_type = :simpo
      @cpo_alpha = 0.0
    end
  end
end
