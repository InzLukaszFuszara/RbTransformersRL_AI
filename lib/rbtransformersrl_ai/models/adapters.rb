# frozen_string_literal: true

require 'fileutils'

module RbTransformersRLAI
  module Models
    # Poprawka LoRA: B(A(x)) * scaling dodane do wyniku warstwy.
    class LoraLayer < Torch::Nn::Module
      def initialize(linear, config)
        super('lora')
        output, input = linear.weight.sizes
        @scaling = config.scaling
        @dropout = register_module('lora_dropout', Torch::Nn::DropoutImpl.new(p: config.lora_dropout))
        # Wagi float16 i bfloat16 gubią małe zmiany, więc adapter uczy się wtedy w float32.
        dtype = Adapters.dtype(linear)
        bound = 1 / Math.sqrt(input)
        @down = register_parameter('lora_A', Torch.empty([config.r, input], dtype: dtype).uniform_(-bound, bound))
        @up = register_parameter('lora_B', Torch.zeros([output, config.r], dtype: dtype))
      end

      def forward(input, linear)
        result = linear.project(input)
        change = Torch.linear(Torch.linear(@dropout.forward(input.to(dtype: @down.scalar_type)), @down), @up)
        (result + (change * @scaling)).to(dtype: result.scalar_type)
      end

      def merge_into(linear)
        linear.weight.copy_(linear.weight + (@up.matmul(@down) * @scaling))
      end

      # Tensory pod nazwami z plików PEFT.
      def tensors
        { 'lora_A.weight' => @down, 'lora_B.weight' => @up }
      end
    end

    # Uczona kopia całej warstwy (modules_to_save). Pierwotna warstwa działa, gdy adapter jest wyłączony.
    class TrainedCopy < Torch::Nn::Module
      def initialize(linear, _config = nil)
        super('trained_copy')
        @weights = { 'weight' => linear.weight, 'bias' => linear.bias }.compact.to_h do |name, value|
          [name, register_parameter(name, value.detach.to(dtype: Adapters.dtype(linear)).clone)]
        end
      end

      def forward(input, linear)
        type = @weights['weight'].scalar_type
        Torch.linear(input.to(dtype: type), *@weights.values_at('weight', 'bias')).to(dtype: linear.weight.scalar_type)
      end

      def merge_into(linear)
        linear.weight.copy_(@weights['weight'])
        linear.bias&.copy_(@weights['bias'])
      end

      def tensors
        @weights
      end
    end

    # Adaptery LoRA modelu zbudowanego z warstw Models::Linear.
    #
    #   model.add_adapter(LoraConfig.new(r: 16))   # uczy się tylko adapter
    #   model.without_adapter { model.generate(ids) }
    #   model.save_adapter('adapter')              # pliki PEFT
    #   model.merge_adapter                        # zwykły model ze zmienionymi wagami
    module Adapters
      DEFAULT = 'default'
      CONFIG_FILE = 'adapter_config.json'
      WEIGHTS_FILE = 'adapter_model.safetensors'
      # Nazwy zapisywane przez PEFT zaczynają się od nazw jego dwóch klas otaczających model.
      PREFIX = 'base_model.model.'

      # Typ wag adaptera warstwy.
      def self.dtype(linear)
        linear.weight.scalar_type == :float64 ? :float64 : :float32
      end

      # Zamraża model i dołącza adapter, który początkowo nic nie zmienia. trainable: czy adapter ma się uczyć?
      def add_adapter(config, name: DEFAULT, trainable: true)
        raise ConfigurationError, "The model already has an adapter #{name.inspect}" if adapter_configs.key?(name)

        layers = adapter_layers(config)
        parameters.each { |parameter| parameter.requires_grad_(false) } if adapter_configs.empty?
        layers.each { |linear, type| linear.attach(name, type.new(linear, config), trainable: trainable) }
        adapter_configs[name] = config
        activate_adapter(name)
        self
      end

      # Dołącza adapter z katalogu zapisanego przez save_adapter albo PEFT.
      def load_adapter(directory, name: DEFAULT, trainable: false)
        add_adapter(LoraConfig.load(File.join(directory, CONFIG_FILE)), name: name, trainable: trainable)
        load_adapter_weights(directory, name: name)
        self
      end

      # Zastępuje wagi dołączonego adaptera wagami z katalogu.
      def load_adapter_weights(directory, name: DEFAULT)
        saved = Safetensors.load(File.join(directory, WEIGHTS_FILE))
        current = adapter_tensors(name)
        differing = (saved.keys | current.keys).reject { |key| saved[key]&.sizes == current[key]&.sizes }
        raise ArgumentError, "Adapter weights do not match the model: #{differing.join(', ')}" unless differing.empty?

        Torch::NoGradGuard.new { current.each { |key, tensor| tensor.copy_(saved[key]) } }
      end

      # Zapisuje adapter_config.json i adapter_model.safetensors.
      def save_adapter(directory, name: DEFAULT)
        config = adapter_configs.fetch(name) { raise ConfigurationError, "The model has no adapter #{name.inspect}" }
        FileUtils.mkdir_p(directory)
        Safetensors.save(File.join(directory, WEIGHTS_FILE), adapter_tensors(name))
        config.save(File.join(directory, CONFIG_FILE))
      end

      # Zamrożona kopia adaptera source pod nazwą name. Model nadal używa source.
      def copy_adapter(source, name)
        add_adapter(adapter_configs.fetch(source), name: name, trainable: false)
        from = adapter_tensors(source)
        Torch::NoGradGuard.new { adapter_tensors(name).each { |key, tensor| tensor.copy_(from[key]) } }
        activate_adapter(source)
      end

      # Wpisuje adapter do wag modelu, usuwa wszystkie adaptery i odmraża model.
      def merge_adapter(name: DEFAULT)
        raise ConfigurationError, "The model has no adapter #{name.inspect}" unless adapter_configs.key?(name)

        linear_layers.each_value { |linear| linear.detach_adapters(merge: name) }
        adapter_configs.clear
        @active_adapter = nil
        parameters.each { |parameter| parameter.requires_grad_(true) }
        self
      end

      # Wykonuje blok z modelem bez adaptera.
      def without_adapter(&)
        with_adapter(nil, &)
      end

      # Wykonuje blok z modelem używającym adaptera name.
      def with_adapter(name)
        previous = active_adapter
        activate_adapter(name)
        yield
      ensure
        activate_adapter(previous)
      end

      def activate_adapter(name)
        unless name.nil? || adapter_configs.key?(name)
          raise ConfigurationError,
                "The model has no adapter #{name.inspect}"
        end

        linear_layers.each_value { |linear| linear.active_adapter = name }
        @active_adapter = name
      end

      def active_adapter
        @active_adapter ||= nil
      end

      def adapters?
        !adapter_configs.empty?
      end

      # Hash nazwa adaptera => LoraConfig.
      def adapter_configs
        @adapter_configs ||= {}
      end

      private

      # Hash pełna nazwa => warstwa liniowa.
      def linear_layers
        @linear_layers ||= named_modules.to_h { |name, layer| [name, layer] }
                                        .select { |_, layer| layer.is_a?(Linear) }
      end

      # Pary [warstwa, klasa adaptera].
      def adapter_layers(config)
        check_saved_modules(config)
        saved, others = linear_layers.partition { |path, _| config.saved?(path) }
        targets = others.select { |path, _| config.target?(path) }
        raise ConfigurationError, "No linear layer matches target_modules #{config.target_modules.inspect}" \
          if targets.empty?

        targets.map { |_, linear| [linear, LoraLayer] } + saved.map { |_, linear| [linear, TrainedCopy] }
      end

      def check_saved_modules(config)
        names = config.saved_modules
        names -= LoraConfig::CLASSIFIER_HEADS if config.task_type == 'SEQ_CLS'
        missing = names.reject { |name| linear_layers.any? { |path, _| ".#{path}".end_with?(".#{name}") } }
        raise ConfigurationError, "No linear layer is named #{missing.join(', ')}" if missing.any?
      end

      def adapter_tensors(name)
        linear_layers.each_with_object({}) do |(path, linear), found|
          linear.adapters[name]&.tensors&.each { |key, tensor| found["#{PREFIX}#{path}.#{key}"] = tensor }
        end
      end
    end

    # Model z innym adapterem albo bez niego, używany jako model odniesienia. Wagi są wspólne z uczonym modelem.
    class AdapterView
      # adapter: nazwa adaptera albo nil.
      def initialize(model, adapter)
        @model = model
        @adapter = adapter
      end

      def forward(input_ids, **options)
        @model.with_adapter(@adapter) { @model.forward(input_ids, **options) }
      end

      # Parametry są wspólne z uczonym modelem, który sam trafia na urządzenie.
      def to(*)
        self
      end
    end
  end
end
