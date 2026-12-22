# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Rozmiary modelu o budowie Llama. Nazwy pól jak w config.json z Transformers.
    class TransformerConfig < Config
      option :vocab_size
      option :hidden_size, 64
      option :intermediate_size
      option :num_hidden_layers, 2
      option :num_attention_heads, 4
      option :num_key_value_heads
      option :rope_theta, 10_000.0
      option :rms_norm_eps, 1e-6
      option :initializer_range, 0.02
      option :tie_word_embeddings, false
      option :residual_dropout, 0.0

      # Rozmiar jednej głowicy uwagi.
      def head_size
        hidden_size / num_attention_heads
      end

      private

      def validate
        raise ConfigurationError, 'vocab_size is required' unless vocab_size

        @intermediate_size ||= 4 * hidden_size
        @num_key_value_heads ||= num_attention_heads
        require_positive(:vocab_size, :hidden_size, :intermediate_size, :num_hidden_layers, :num_attention_heads)
        check_heads
      end

      def check_heads
        raise ConfigurationError, 'hidden_size must be divisible by num_attention_heads' \
          unless (hidden_size % num_attention_heads).zero?
        raise ConfigurationError, 'hidden_size / num_attention_heads must be even' unless head_size.even?
        raise ConfigurationError, 'num_attention_heads must be divisible by num_key_value_heads' \
          unless (num_attention_heads % num_key_value_heads).zero?
      end
    end
  end
end
