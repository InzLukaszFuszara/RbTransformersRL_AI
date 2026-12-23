# frozen_string_literal: true

module RbTransformersRLAI
  # Tokenizery używane przez trenerów.
  module Tokenization
    # Wynik tokenizacji: identyfikatory i przedziały znaków [początek, koniec) każdego tokenu.
    Encoding = Struct.new(:ids, :offsets)

    # Interfejs tokenizera. Podklasa definiuje
    # encode(text, add_special_tokens: true) -> Encoding, decode(ids) -> String,
    # token_id(token) -> Integer lub nil, special_token_ids -> Array i vocab_size.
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

      # Token specjalny, którym szablon kończy wypowiedź asystenta, albo nil.
      def end_of_turn_token_id
        messages = [{ role: 'user', content: 'dummy' }, { role: 'assistant', content: 'dummy reply' }]
        ending = apply_chat_template(messages).rpartition('dummy reply').last
        last = encode(ending, add_special_tokens: false).ids.reverse_each.find do |id|
          !decode([id], skip_special_tokens: false).strip.empty?
        end
        last if special_token_ids.include?(last)
      end

      # Tekst rozmowy zgodny z szablonem. Argumenty jak w ChatTemplates::JinjaTemplate#render; chat_template
      # zastępuje szablon tokenizera.
      def apply_chat_template(messages, chat_template: self.chat_template, **options)
        render(chat_template, messages, **options).text
      end

      # Tokenizuje rozmowę. Zwraca input_ids i assistant_masks (1 dla tokenów odpowiedzi asystenta, które
      # szablon zaznacza blokami generation). Argumenty jak w apply_chat_template.
      def encode_chat(messages, chat_template: self.chat_template, **options)
        rendered = render(chat_template, messages, **options)
        encoding = encode(rendered.text, add_special_tokens: false)
        { input_ids: encoding.ids, assistant_masks: assistant_mask(encoding.offsets, rendered.assistant_spans) }
      end

      private

      def render(template, messages, **options)
        raise ConfigurationError, 'The tokenizer has no chat template' unless template

        template.render(messages, **options)
      end

      def fetch_id(token)
        token_id(token) || raise(ConfigurationError, "Token #{token.inspect} is not in the vocabulary")
      end

      def assistant_mask(offsets, spans)
        offsets.map { |first, last| spans.any? { |start, stop| first < stop && last > start } ? 1 : 0 }
      end
    end
  end
end
