# frozen_string_literal: true

module RbTransformersRLAI
  # Przygotowanie modelu przez trenera: urządzenie, adapter LoRA i tryb warstw dropout.
  module ModelSetup
    private

    def prepare_model(peft_config)
      model.to(args.device)
      add_adapter(peft_config) if peft_config
      model.gradient_checkpointing_enable if args.gradient_checkpointing
    end

    def add_adapter(config)
      raise ConfigurationError, 'peft_config requires a model with Models::Adapters' \
        unless model.is_a?(Models::Adapters)
      raise ConfigurationError, 'Merge the adapter of the model before passing peft_config' if model.adapters?

      model.add_adapter(config)
      @new_adapter = true
    end

    # Czy uczy się adapter, a nie cały model?
    def adapters?
      model.is_a?(Models::Adapters) && model.adapters?
    end

    # Przy disable_dropout warstwy dropout pozostają w trybie eval także w czasie treningu.
    def training_mode(enabled)
      model.train(enabled)
      model.modules.each { |layer| layer.eval if layer.class.name.include?('Dropout') } if args.disable_dropout
    end
  end
end
