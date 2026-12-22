# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia DistillationTrainer. Każdy prompt dostaje jedną odpowiedź, a generowanie obejmuje partie całego kroku.
  class DistillationConfig < GenerativeConfig
    # 0.0: dywergencja KL nauczyciela od ucznia, 1.0: odwrotna, wartości pośrednie: uogólniona Jensena-Shannona.
    option :beta, 1.0

    def num_generations = 1
    def num_generations_eval = 1
    def num_iterations = 1
    def steps_per_generation = gradient_accumulation_steps
    def generate_every = gradient_accumulation_steps
    def prompts_per_generation = per_device_train_batch_size * gradient_accumulation_steps

    private

    def validate
      super
      raise ConfigurationError, 'beta must be between 0 and 1' unless beta.between?(0, 1)
    end
  end
end
