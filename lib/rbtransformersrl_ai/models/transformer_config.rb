# frozen_string_literal: true

require 'json'

module RbTransformersRLAI
  module Models
    # Budowa modelu Llama, Qwen2 lub Qwen3. Nazwy pól jak w config.json z Transformers.
    class TransformerConfig < Config
      # Rodziny modeli: qwen2 ma wyrazy wolne w q_proj, k_proj i v_proj, a qwen3 normalizuje zapytania i klucze.
      MODEL_TYPES = %w[llama qwen2 qwen3].freeze

      option :model_type, 'llama'
      option :vocab_size
      option :hidden_size, 64
      option :intermediate_size
      option :num_hidden_layers, 2
      option :num_attention_heads, 4
      option :num_key_value_heads
      # Rozmiar głowicy, domyślnie hidden_size / num_attention_heads.
      option :head_dim
      option :max_position_embeddings, 2048
      option :rope_theta, 10_000.0
      # Skalowanie RoPE, np. { rope_type: 'linear', factor: 2.0 }; rodzaje w RotaryEmbedding::TYPES.
      option :rope_scaling
      option :rms_norm_eps, 1e-6
      option :initializer_range, 0.02
      option :tie_word_embeddings, false
      option :attention_bias, false
      option :mlp_bias, false
      option :attention_dropout, 0.0
      option :residual_dropout, 0.0
      option :bos_token_id
      option :eos_token_id
      option :pad_token_id

      # Wczytuje config.json zapisany przez Transformers albo gem.
      def self.load(path)
        new(**HuggingFaceConfig.parse(JSON.parse(File.read(path, encoding: 'UTF-8'), symbolize_names: true)))
      end

      # Rozmiar jednej głowicy uwagi.
      def head_size
        head_dim
      end

      # Czy q_proj, k_proj i v_proj mają wyraz wolny?
      def input_bias?
        model_type == 'qwen2' || attention_bias
      end

      # Czy o_proj ma wyraz wolny?
      def output_bias?
        model_type != 'qwen2' && attention_bias
      end

      # Czy zapytania i klucze są normalizowane?
      def query_key_norm?
        model_type == 'qwen3'
      end

      private

      def validate
        raise ConfigurationError, 'vocab_size is required' unless vocab_size

        fill_defaults
        require_one_of(:model_type, MODEL_TYPES)
        require_positive(:vocab_size, :hidden_size, :intermediate_size, :num_hidden_layers, :num_attention_heads,
                         :num_key_value_heads, :head_dim, :max_position_embeddings)
        check_heads
        check_rope_scaling if rope_scaling
      end

      def fill_defaults
        @intermediate_size ||= 4 * hidden_size
        @num_key_value_heads ||= num_attention_heads
        @head_dim ||= hidden_size / num_attention_heads if (hidden_size % num_attention_heads).zero?
        @rope_scaling = rope_scaling&.transform_keys(&:to_sym)
      end

      def check_heads
        raise ConfigurationError, 'hidden_size must be divisible by num_attention_heads' \
          unless head_dim
        raise ConfigurationError, "The size of an attention head must be even, got #{head_size}" unless head_size.even?
        raise ConfigurationError, 'num_attention_heads must be divisible by num_key_value_heads' \
          unless (num_attention_heads % num_key_value_heads).zero?
      end

      def check_rope_scaling
        type = rope_scaling[:rope_type]
        required = RotaryEmbedding::TYPES.fetch(type) do
          raise ConfigurationError, "Unsupported rope_type: #{type.inspect}. " \
                                    "Expected one of #{RotaryEmbedding::TYPES.keys.join(', ')}"
        end
        missing = required.reject { |name| rope_scaling[name] }
        raise ConfigurationError, "rope_scaling requires #{missing.join(', ')}" unless missing.empty?
      end
    end
  end
end
