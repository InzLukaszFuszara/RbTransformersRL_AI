# frozen_string_literal: true

module RbTransformersRLAI
  # Zamiana wiadomości na tekst dla modelu.
  module ChatTemplates
    # Tekst rozmowy i przedziały znaków [początek, koniec) wygenerowane przez asystenta.
    Rendered = Struct.new(:text, :assistant_spans)

    # Format ChatML: <|im_start|>rola\ntreść<|im_end|>\n.
    class ChatML
      START = '<|im_start|>'
      STOP = '<|im_end|>'
      SPECIAL_TOKENS = [START, STOP].freeze

      # add_generation_prompt dopisuje nagłówek odpowiedzi asystenta,
      # continue_final_message pomija znacznik końca ostatniej wiadomości.
      def render(messages, add_generation_prompt: false, continue_final_message: false)
        text = +''
        spans = []
        messages.each { |message| append(text, spans, message) }
        text.delete_suffix!("#{STOP}\n") if continue_final_message
        text << "#{START}assistant\n" if add_generation_prompt
        Rendered.new(text, spans.map { |first, last| [first, [last, text.length].min] })
      end

      private

      def append(text, spans, message)
        role, content = message.values_at(:role, :content)
        text << "#{START}#{role}\n"
        first = text.length
        text << "#{content}#{STOP}"
        spans << [first, text.length] if role == 'assistant'
        text << "\n"
      end
    end
  end
end
