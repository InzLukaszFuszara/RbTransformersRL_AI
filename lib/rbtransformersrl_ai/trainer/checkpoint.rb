# frozen_string_literal: true

require 'fileutils'
require 'json'

module RbTransformersRLAI
  # Zapis i odczyt stanu treningu: wagi, optymalizator i liczniki. Z modelu z adapterami zapisywane są tylko adaptery,
  # więc wznowienie wymaga tego samego modelu bazowego.
  module Checkpoint
    WEIGHTS = 'weights.pt'
    OPTIMIZER = 'optimizer.pt'
    STATE = 'trainer_state.json'

    module_function

    def save(directory, model:, optimizer:, state:)
      FileUtils.mkdir_p(directory)
      save_model(directory, model)
      Torch.save(optimizer, File.join(directory, OPTIMIZER))
      File.write(File.join(directory, STATE), JSON.pretty_generate(state))
    end

    # Wczytuje wagi i optymalizator do podanych obiektów i zwraca liczniki. Używaj tylko zaufanych plików.
    def load(directory, model:, optimizer:)
      load_model(directory, model)
      Torch.load(optimizer, File.join(directory, OPTIMIZER))
      JSON.parse(File.read(File.join(directory, STATE), encoding: 'UTF-8'), symbolize_names: true)
    end

    def save_model(directory, model)
      return Torch.save(model, File.join(directory, WEIGHTS)) unless adapters?(model)

      model.adapter_configs.each_key { |name| model.save_adapter(adapter_directory(directory, name), name: name) }
    end

    def load_model(directory, model)
      return Torch.load(model, File.join(directory, WEIGHTS)) unless adapters?(model)

      model.adapter_configs.each_key do |name|
        model.load_adapter_weights(adapter_directory(directory, name), name: name)
      end
    end

    # Jak w PEFT: adapter default leży w głównym katalogu, pozostałe w podkatalogach.
    def adapter_directory(directory, name)
      name == Models::Adapters::DEFAULT ? directory : File.join(directory, name)
    end

    def adapters?(model)
      model.is_a?(Models::Adapters) && model.adapters?
    end
    private_class_method :save_model, :load_model, :adapter_directory, :adapters?
  end
end
