# frozen_string_literal: true

module RbTransformersRLAI
  module Tokenization
    # Tokenizer z pliku tokenizer.json. Wymaga gemu tokenizers.
    #
    #   HuggingFaceTokenizer.from_file('tokenizer.json', eos_token: '<|im_end|>')
    class HuggingFaceTokenizer < Base
      # Wczytuje tokenizer.json. Pozostałe argumenty jak w new.
      def self.from_file(path, **)
        require 'tokenizers'
        new(::Tokenizers::Tokenizer.from_file(path.to_s), **)
      end

      # tokenizer: obiekt Tokenizers::Tokenizer.
      def initialize(tokenizer, **)
        super(**)
        @tokenizer = tokenizer
      end

      def vocab_size
        @tokenizer.vocab_size
      end

      def token_id(token)
        @tokenizer.token_to_id(token)
      end

      # Rozmowa zawiera już tokeny specjalne szablonu, więc encode_chat nie dodaje kolejnych.
      def encode(text, add_special_tokens: true)
        result = @tokenizer.encode(text, add_special_tokens: add_special_tokens)
        Encoding.new(result.ids, result.offsets)
      end

      def decode(ids, skip_special_tokens: true)
        @tokenizer.decode(ids, skip_special_tokens: skip_special_tokens)
      end
    end
  end
end
