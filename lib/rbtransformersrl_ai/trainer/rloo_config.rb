# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia RLOOTrainer.
  class RLOOConfig < RolloutConfig
    # Kara KL jest odejmowana od nagrody.
    option :beta, 0.05
    # Sprowadza przewagi całego generowania do średniej 0 i odchylenia 1.
    option :normalize_advantages, false
    # Zakres [od, do], do którego przycinana jest nagroda.
    option :reward_clip_range

    private

    def check_options
      super
      return if reward_clip_range.nil? || (reward_clip_range.length == 2 && reward_clip_range.reduce(:<=))

      raise ConfigurationError, 'reward_clip_range must be [min, max]'
    end
  end
end
