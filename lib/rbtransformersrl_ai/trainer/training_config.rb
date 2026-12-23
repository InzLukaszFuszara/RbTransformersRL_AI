# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia wspólne dla trenerów. Nazwy i wartości domyślne jak w TrainingArguments, poza zapisem punktów
  # kontrolnych i ewaluacją, które wymagają podania save_steps i eval_steps.
  class TrainingConfig < Config
    option :output_dir, 'trainer_output'
    option :per_device_train_batch_size, 8
    option :per_device_eval_batch_size, 8
    option :gradient_accumulation_steps, 1
    option :num_train_epochs, 3
    option :max_steps
    option :learning_rate, 5e-5
    option :lr_scheduler_type, :linear
    option :warmup_steps, 0
    option :weight_decay, 0.0
    option :adam_beta1, 0.9
    option :adam_beta2, 0.999
    option :adam_epsilon, 1e-8
    option :max_grad_norm, 1.0
    option :logging_steps, 10
    option :eval_steps
    option :save_steps
    option :seed, 42
    option :device, 'cpu'
    option :pad_to_multiple_of
    option :disable_dropout, false
    # Mniej pamięci za cenę dłuższego kroku, patrz Models::GradientCheckpointing.
    option :gradient_checkpointing, false

    private

    def validate
      @lr_scheduler_type = lr_scheduler_type.to_sym
      require_positive(:per_device_train_batch_size, :per_device_eval_batch_size, :gradient_accumulation_steps,
                       :num_train_epochs, :max_steps, :logging_steps, :eval_steps, :save_steps, :pad_to_multiple_of)
      require_one_of(:lr_scheduler_type, Schedules::NAMES)
    end
  end
end
