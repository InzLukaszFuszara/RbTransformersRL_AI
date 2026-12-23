# frozen_string_literal: true

module RbTransformersRLAI
  module Tokenization
    # Tokenizer bez pliku słownika: bajty UTF-8 mają identyfikatory 0–255, a tokeny specjalne kolejne.
    #
    #   ByteTokenizer.new.encode('Ala').ids # => [65, 108, 97]
    class ByteTokenizer < Base
      PAD = '<|pad|>'
      EOS = '<|endoftext|>'

      attr_reader :special_tokens

      def initialize(chat_template: ChatTemplates::ChatML.new)
        super(eos_token: EOS, pad_token: PAD, chat_template: chat_template)
        tokens = [PAD, EOS, *chat_template.special_tokens]
        @special_tokens = tokens.each_with_index.to_h { |token, index| [token, 256 + index] }.freeze
        @names = @special_tokens.invert
        @pattern = Regexp.union(tokens)
      end

      def vocab_size
        256 + special_tokens.size
      end

      def special_token_ids
        special_tokens.values
      end

      def token_id(token)
        special_tokens[token]
      end

      # Nie dodaje tokenów specjalnych; rozpoznaje te, które są w tekście.
      def encode(text, **)
        encoding = Encoding.new([], [])
        position = 0
        text.encode(::Encoding::UTF_8).split(/(#{@pattern})/).each do |part|
          append(encoding, part, position)
          position += part.length
        end
        encoding
      end

      # Tokeny specjalne są pomijane, chyba że skip_special_tokens: false.
      def decode(ids, skip_special_tokens: true)
        bytes = ids.map { |id| id < 256 ? [id].pack('C') : special_name(id, skip_special_tokens) }
        bytes.join.force_encoding(::Encoding::UTF_8).scrub
      end

      private

      def special_name(id, skip)
        name = @names.fetch(id) { raise ArgumentError, "Unknown token id #{id}" }
        skip ? ''.b : name.b
      end

      def append(encoding, part, position)
        if (id = special_tokens[part])
          encoding.ids << id
          encoding.offsets << [position, position + part.length]
          return
        end

        part.each_char.with_index(position) do |char, index|
          encoding.ids.concat(char.bytes)
          encoding.offsets.concat([[index, index + 1]] * char.bytesize)
        end
      end
    end
  end
end
