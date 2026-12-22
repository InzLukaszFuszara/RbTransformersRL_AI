# frozen_string_literal: true

require 'fileutils'

module RbTransformersRLAI
  module Models
    # Zapis, odczyt i inicjalizacja modeli gema.
    class PretrainedModel < Torch::Nn::Module
      CONFIG_FILE = 'config.json'
      WEIGHTS_FILE = 'model.pt'

      # Odtwarza model zapisany przez save_pretrained. Wczytuj tylko zaufane pliki.
      def self.from_pretrained(directory)
        model = new(TransformerConfig.load(File.join(directory, CONFIG_FILE)))
        Torch.load(model, File.join(directory, WEIGHTS_FILE))
        model
      end

      attr_reader :config

      def initialize(config, name)
        super(name)
        @config = config
        @backbone = register_module('model', Backbone.new(config))
      end

      # Zapisuje config.json i wagi.
      def save_pretrained(directory)
        FileUtils.mkdir_p(directory)
        config.save(File.join(directory, CONFIG_FILE))
        Torch.save(self, File.join(directory, WEIGHTS_FILE))
      end

      # Liczba uczonych wartości.
      def num_parameters
        parameters.sum(&:numel)
      end

      private

      # Losuje macierze wag z rozkładu normalnego, jak Transformers.
      def initialize_weights
        Torch::NoGradGuard.new do
          parameters.each { |weight| weight.normal_(0.0, config.initializer_range) if weight.dim > 1 }
        end
      end
    end
  end
end
