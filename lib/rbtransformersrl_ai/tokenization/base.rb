# frozen_string_literal: true

module RbTransformersRLAI
  # Tokenizery używane przez trenerów.
  module Tokenization
    # Wynik tokenizacji: identyfikatory i przedziały znaków [początek, koniec) każdego tokenu.
    Encoding = Struct.new(:ids, :offsets)

    # Interfejs tokenizera. Podklasa definiuje
    # encode(text, add_special_tokens: true) -> Encoding, decode(ids) -> String,
    # token_id(token) -> Integer lub nil i vocab_size.
    class Base
      attr_reader :eos_token, :pad_token, :chat_template

      def initialize(eos_token:, pad_token: nil, chat_template: ChatTemplates::ChatML.new)
        @eos_token = eos_token
        @pad_token = pad_token || eos_token
        @chat_template = chat_template
      end

      def eos_token_id
        fetch_id(eos_token)
      end

      def pad_token_id
        fetch_id(pad_token)
      end

      # Tekst rozmowy zgodny z szablonem.
      def apply_chat_template(messages, **)
        chat_template.render(messages, **).text
      end

      # Tokenizuje rozmowę. Zwraca input_ids i assistant_masks (1 dla tokenów odpowiedzi asystenta).
      def encode_chat(messages, **)
        rendered = chat_template.render(messages, **)
        encoding = encode(rendered.text, add_special_tokens: false)
        { input_ids: encoding.ids, assistant_masks: assistant_mask(encoding.offsets, rendered.assistant_spans) }
      end

      private

      def fetch_id(token)
        token_id(token) || raise(ConfigurationError, "Token #{token.inspect} is not in the vocabulary")
      end

      def assistant_mask(offsets, spans)
        offsets.map { |first, last| spans.any? { |start, stop| first < stop && last > start } ? 1 : 0 }
      end
    end
  end
end
