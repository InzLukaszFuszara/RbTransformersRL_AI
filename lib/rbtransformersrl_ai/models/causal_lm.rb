# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Model przyczynowy: Llama, Qwen2 lub Qwen3.
    #
    #   config = Models::TransformerConfig.new(vocab_size: 260)
    #   logits = Models::CausalLM.new(config).forward(input_ids) # [partia, długość, 260]
    class CausalLM < PretrainedModel
      HEAD = 'lm_head.weight'
      ARCHITECTURE = 'ForCausalLM'

      def initialize(config)
        super(config, 'causal_lm')
        @head = register_module('lm_head', Models.linear(config.hidden_size, config.vocab_size)) \
          unless config.tie_word_embeddings
        initialize_weights
      end

      # Zwraca logity. attention_mask: 1 dla tokenów, 0 dla uzupełnienia. Dla wierszy z kilkoma sekwencjami
      # podaj zamiast niej position_ids liczone od zera w każdej sekwencji.
      def forward(input_ids, attention_mask: nil, position_ids: nil)
        hidden = @backbone.forward(input_ids, attention_mask: attention_mask, position_ids: position_ids)
        @head ? @head.forward(hidden) : hidden.matmul(@backbone.embedding.parameters.first.t)
      end

      # Dopisuje tokeny do jednego promptu i zwraca tylko nowe identyfikatory. temperature: 0 wybiera zawsze
      # najbardziej prawdopodobny token. Bez pamięci podręcznej kluczy, do krótkich tekstów.
      def generate(prompt_ids, max_new_tokens:, eos_token_id: nil, temperature: 0, generator: nil)
        raise ArgumentError, 'prompt_ids must not be empty' if prompt_ids.empty?

        generated = []
        Torch::NoGradGuard.new do
          while generated.length < max_new_tokens && (generated.empty? || generated.last != eos_token_id)
            logits = forward(Torch.tensor([prompt_ids + generated], device: device))[0][-1]
            generated << next_token(logits, temperature, generator)
          end
        end
        generated
      end

      private

      def next_token(logits, temperature, generator)
        return logits.argmax.item if temperature.zero?

        probabilities = (logits.to(dtype: :float32) / temperature).softmax(-1)
        Torch.multinomial(probabilities, 1, false, generator: generator).item
      end
    end
  end
end
