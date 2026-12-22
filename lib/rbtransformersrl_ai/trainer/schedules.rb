# frozen_string_literal: true

module RbTransformersRLAI
  # Mnożniki współczynnika uczenia, jak get_scheduler w Transformers.
  module Schedules
    NAMES = %i[linear cosine constant constant_with_warmup].freeze

    # Mnożnik dla kroku liczonego od zera.
    def self.factor(name, step, warmup_steps:, total_steps:)
      return 1.0 if name == :constant
      return step.fdiv(warmup_steps) if step < warmup_steps
      return 1.0 if name == :constant_with_warmup

      progress = (step - warmup_steps).fdiv([total_steps - warmup_steps, 1].max)
      factor = name == :cosine ? 0.5 * (1.0 + Math.cos(Math::PI * progress)) : 1.0 - progress
      [factor, 0.0].max
    end
  end
end
