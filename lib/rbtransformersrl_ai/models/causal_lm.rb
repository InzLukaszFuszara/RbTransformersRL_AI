# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Model przyczynowy: Llama, Qwen2 lub Qwen3.
    #
    #   config = Models::TransformerConfig.new(vocab_size: 260)
    #   logits = Models::CausalLM.new(config).forward(input_ids) # [partia, długość, 260]
    class CausalLM < PretrainedModel
      include Generation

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
      # logits_to_keep: liczba ostatnich pozycji, dla których liczyć logity (domyślnie wszystkie).
      # cache: KeyValueCache z poprzednich wywołań.
      def forward(input_ids, attention_mask: nil, position_ids: nil, cache: nil, logits_to_keep: nil)
        hidden = @backbone.forward(input_ids, attention_mask: attention_mask, position_ids: position_ids, cache: cache)
        hidden = hidden.narrow(1, -logits_to_keep, logits_to_keep) if logits_to_keep
        @head ? @head.forward(hidden) : hidden.matmul(@backbone.embedding.parameters.first.t)
      end
    end
  end
end
