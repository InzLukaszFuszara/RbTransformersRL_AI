# frozen_string_literal: true

module RbTransformersRLAI
  # Kopie modeli i mieszanie wag.
  module Models
    module_function

    # Zamrożona kopia modelu w trybie eval. Klasa modelu musi mieć konstruktor new(config) i metodę config.
    def create_reference_model(model)
      reference = build_like(model)
      copy_parameters(model, reference)
      freeze(reference)
    end

    # Nowy model klasy type z ustawieniami, urządzeniem i typem wag modelu model.
    def build_like(model, type = model.class)
      raise ConfigurationError, 'Merge the adapter before copying the model' \
        if model.is_a?(Adapters) && model.adapters?

      parameter = model.parameters.first
      built = type.new(model.config)
      built.to(parameter.device)
      built.to(parameter.scalar_type)
      built
    end

    # Wyłącza gradienty i dropout.
    def freeze(model)
      model.parameters.each { |parameter| parameter.requires_grad_(false) }
      model.eval
      model
    end

    # target = weight * source + (1 - weight) * target. partial: true pomija parametry tylko jednego modelu.
    def copy_parameters(source, target, weight: 1.0, partial: false)
      from = named(source)
      to = named(target)
      raise ArgumentError, 'Models have different parameters' unless partial || from.keys == to.keys

      Torch::NoGradGuard.new do
        (from.keys & to.keys).each do |name|
          to[name].lerp_(from[name], weight)
        end
      end
    end

    # Parametry modelu jako zwykły Hash nazwa => tensor.
    def named(model)
      model.named_parameters.to_h { |name, parameter| [name, parameter] }
    end
  end
end
