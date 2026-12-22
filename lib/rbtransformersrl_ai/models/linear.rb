# frozen_string_literal: true

module RbTransformersRLAI
  # Modele i ich warstwy.
  module Models
    # Warstwa liniowa, do której można dołączać adaptery (LoraLayer, TrainedCopy). Parametry nazywają się jak
    # w nn.Linear, więc adapter nie zmienia formatu wag modelu.
    class Linear < Torch::Nn::Module
      attr_reader :weight, :bias, :adapters
      # Nazwa używanego adaptera albo nil, gdy warstwa ma działać bez adaptera.
      attr_accessor :active_adapter

      def initialize(input, output, bias: false)
        super('linear')
        @adapters = {}
        bound = 1 / Math.sqrt(input)
        @weight = register_parameter('weight', Torch.empty([output, input]).uniform_(-bound, bound))
        @bias = register_parameter('bias', Torch.empty([output]).uniform_(-bound, bound)) if bias
      end

      def forward(input)
        adapter = adapters[active_adapter]
        adapter ? adapter.forward(input, self) : project(input)
      end

      # Wynik bez adaptera.
      def project(input)
        Torch.linear(input, weight, bias)
      end

      # Dodaje adapter pod nazwą name i zaczyna go używać. trainable: czy adapter ma się uczyć?
      def attach(name, adapter, trainable: true)
        adapter.to(weight.device)
        adapter.train(is_training)
        adapter.parameters.each { |parameter| parameter.requires_grad_(trainable) }
        adapters[name] = register_module("adapter_#{name}", adapter)
        @active_adapter = name
      end

      # Usuwa wszystkie adaptery. Z merge wpisuje najpierw wskazany do wag warstwy.
      def detach_adapters(merge: nil)
        Torch::NoGradGuard.new { adapters[merge].merge_into(self) } if adapters.key?(merge)
        adapters.each_key { |name| unregister_module("adapter_#{name}") }
        adapters.clear
        @active_adapter = nil
      end
    end

    # Warstwa liniowa.
    def self.linear(input, output, bias: false)
      Linear.new(input, output, bias: bias)
    end
  end
end
