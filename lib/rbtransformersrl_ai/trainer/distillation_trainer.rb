# frozen_string_literal: true

module RbTransformersRLAI
  # Destylacja: uczeń pisze odpowiedzi i zbliża rozkład swoich tokenów do rozkładu nauczyciela.
  #
  #   DistillationTrainer.new(model: maly, teacher_model: duzy, tokenizer: tokenizer,
  #                           train_dataset: [{ prompt: 'Niebo jest' }], args: DistillationConfig.new).train
  #
  # Oba modele muszą mieć ten sam słownik. rollout_func: patrz GenerativeTrainer.
  class DistillationTrainer < GenerativeTrainer
    include RolloutBuffer
    include Teacher

    def initialize(teacher_model:, args: DistillationConfig.new, **options)
      super(args: args, **options)
      prepare_teacher(teacher_model)
    end

    private

    def compute_loss(inputs, _num_items)
      length = inputs[:completion_ids].size(1)
      # Liczba tokenów dotyczy wszystkich partii kroku, a BaseTrainer dzieli stratę przez liczbę tych partii.
      items = inputs[:num_items].fdiv(training? ? args.steps_per_generation : 1)
      distillation_loss(inputs[:loss_mask], items, temperature: args.temperature) do |source|
        completion_logits(source, inputs).first.narrow(1, 0, length)
      end
    end
  end
end
