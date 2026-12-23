# frozen_string_literal: true

require 'fileutils'

module RbTransformersRLAI
  module Models
    # Zapis, odczyt i inicjalizacja modeli. Podklasa ma stałe HEAD (nazwa wag głowicy) i ARCHITECTURE.
    class PretrainedModel < Torch::Nn::Module
      include Adapters

      CONFIG_FILE = 'config.json'
      # Wagi zapisane przez wersje gema do 0.3.0.
      LEGACY_WEIGHTS_FILE = 'model.pt'
      # Wagi głowic innych klas i zapisane stałe, które nie są parametrami modelu.
      IGNORED_WEIGHTS = /\A(lm_head|score)\.weight\z|\.rotary_emb\.inv_freq\z/

      # Wczytuje model z katalogu w formacie Hugging Face: config.json i model.safetensors, także w częściach.
      # dtype: typ wag, np. :bfloat16; domyślnie taki jak w pliku. Brak wag głowicy klasyfikatora oznacza
      # model przyczynowy: głowica zostaje losowa.
      def self.from_pretrained(directory, dtype: nil)
        model = new(TransformerConfig.load(File.join(directory, CONFIG_FILE)))
        legacy = File.join(directory, LEGACY_WEIGHTS_FILE)
        if File.file?(legacy)
          Torch.load(model, legacy)
          model.to(dtype) if dtype
        else
          model.load_weights(WeightFiles.each(directory), dtype: dtype)
        end
        model
      end

      attr_reader :config

      def initialize(config, name)
        super(name)
        @config = config
        @backbone = register_module('model', Backbone.new(config))
      end

      # Zapisuje config.json i model.safetensors. Większe modele są dzielone na pliki po max_shard_size bajtów.
      # Wcześniejsze pliki wag w katalogu są usuwane. Gdy model ma adapter, zapisuje tylko adapter (save_adapter).
      def save_pretrained(directory, max_shard_size: 5_000_000_000)
        return save_adapter(directory) if adapters?

        WeightFiles.save(directory, Models.named(self), max_shard_size: max_shard_size)
        file = HuggingFaceConfig.dump(config, head: self.class::ARCHITECTURE, dtype: parameters.first.dtype)
        File.write(File.join(directory, CONFIG_FILE), JSON.pretty_generate(file))
      end

      # Kopiuje wagi z par [nazwa, tensor]. Pierwszy tensor ustala typ modelu, jeśli nie podano dtype.
      def load_weights(weights, dtype: nil)
        missing = Models.named(self)
        weights.each do |name, tensor|
          to(dtype ||= tensor.scalar_type) if missing.length == parameters.length
          copy_weight(name, missing.delete(name), tensor)
        end
        missing.delete(self.class::HEAD) if instance_of?(SequenceClassifier)
        raise ArgumentError, "Missing weights: #{missing.keys.join(', ')}" unless missing.empty?
      end

      # Niezależna kopia o tych samych wagach, trybie pracy i uczonych parametrach. Korzysta z niej też rbtorchrl_ai,
      # gdy tworzy sieć docelową.
      def deep_copy
        copy = Models.build_like(self)
        Models.copy_parameters(self, copy)
        parameters.zip(copy.parameters) { |source, target| target.requires_grad_(source.requires_grad) }
        copy.gradient_checkpointing_enable if @backbone.gradient_checkpointing
        copy.train(is_training)
        copy
      end

      # Włącza ponowne liczenie bloków w backward, patrz GradientCheckpointing.
      def gradient_checkpointing_enable
        @backbone.gradient_checkpointing = true
      end

      # Wyłącza ponowne liczenie bloków.
      def gradient_checkpointing_disable
        @backbone.gradient_checkpointing = false
      end

      # Liczba uczonych wartości.
      def num_parameters
        parameters.sum(&:numel)
      end

      private

      def device
        parameters.first.device
      end

      def copy_weight(name, parameter, tensor)
        unless parameter
          return if IGNORED_WEIGHTS.match?(name)

          raise ArgumentError, "Unexpected weight #{name}"
        end
        raise ArgumentError, "Weight #{name} has shape #{tensor.sizes}, expected #{parameter.sizes}" \
          unless parameter.sizes == tensor.sizes

        Torch::NoGradGuard.new { parameter.copy_(tensor) }
      end

      # Losuje macierze wag z rozkładu normalnego i zeruje wyrazy wolne, jak Transformers.
      def initialize_weights
        Torch::NoGradGuard.new do
          Models.named(self).each do |name, weight|
            weight.normal_(0.0, config.initializer_range) if weight.dim > 1
            weight.zero_ if name.end_with?('.bias')
          end
        end
      end
    end
  end
end
