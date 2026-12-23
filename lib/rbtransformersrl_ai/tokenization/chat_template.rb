# frozen_string_literal: true

module RbTransformersRLAI
  # Zamiana wiadomości na tekst dla modelu.
  module ChatTemplates
    # Tekst rozmowy i przedziały znaków [początek, koniec) wygenerowane przez asystenta.
    Rendered = Struct.new(:text, :assistant_spans)

    DIRECTORY = File.expand_path('../chat_templates', __dir__)
    private_constant :DIRECTORY

    # Odpowiednik get_training_chat_template: szablon z blokami generation, które zaznaczają odpowiedzi
    # asystenta. Zwraca nil, jeśli source już je ma. Dla szablonów Llama 3, Qwen2, Qwen2.5, Qwen3, SmolLM2
    # i DeepSeek R1 Distill gem ma gotowe wersje z TRL, a inne bez tych bloków zgłaszają ConfigurationError.
    def self.training_template(source)
      stored = Dir.glob(File.join(DIRECTORY, '*_training.jinja')).find do |path|
        File.read(path.sub('_training.jinja', '.jinja'), encoding: 'UTF-8').chomp == source.chomp
      end
      return File.read(stored, encoding: 'UTF-8') if stored
      return if source.match?(Jinja::Template::GENERATION)

      raise ConfigurationError, 'The chat template has no {% generation %} blocks and no training version is known. ' \
                                'Add the blocks around assistant messages'
    end

    # Szablon Jinja, np. z tokenizer_config.json.
    #
    #   template = ChatTemplates::JinjaTemplate.new(File.read('chat_template.jinja'), bos_token: '<s>')
    #   template.render([{ role: 'user', content: 'Cześć' }], add_generation_prompt: true).text
    class JinjaTemplate
      # Dopisywany do ostatniej wiadomości, aby znaleźć jej koniec w gotowym tekście.
      CONTINUE_TAG = 'CONTINUE_FINAL_MESSAGE_TAG '
      REASONING = %w[reasoning_content thinking reasoning].freeze
      private_constant :CONTINUE_TAG, :REASONING

      attr_reader :source, :variables

      # variables: wartości widoczne w każdym szablonie, np. tokeny specjalne.
      def initialize(source, **variables)
        @source = source
        @variables = variables
        @template = Jinja::Template.new(source)
      end

      # add_generation_prompt dopisuje nagłówek odpowiedzi asystenta, a continue_final_message ucina tekst na końcu
      # treści ostatniej wiadomości. tools: lista opisów funkcji; pozostałe argumenty trafiają do szablonu.
      def render(messages, add_generation_prompt: false, continue_final_message: false, tools: nil, **options)
        raise ArgumentError, 'Use either add_generation_prompt or continue_final_message' \
          if add_generation_prompt && continue_final_message

        messages = messages.map { |message| normalize(message) }
        messages = tag_last(messages) if continue_final_message
        result = @template.render(**variables, messages: messages, tools: tools, documents: nil,
                                               add_generation_prompt: add_generation_prompt, **options)
        text = continue_final_message ? cut(result.text) : result.text
        Rendered.new(text, result.spans.map { |first, last| [first, [last, text.length].min] })
      end

      # Szablon zaznaczający odpowiedzi asystenta: ten sam albo jego wersja z ChatTemplates.training_template.
      def training_version
        training = ChatTemplates.training_template(source)
        training ? JinjaTemplate.new(training, **variables) : self
      end

      # Tokeny specjalne, które musi znać ByteTokenizer.
      def special_tokens
        source.scan(/<\|\w+\|>/).uniq
      end

      private

      # Jak Transformers: pomija pola nil, a tok rozumowania udostępnia pod nazwą reasoning_content.
      def normalize(message)
        message = message.transform_keys(&:to_s).compact
        reasoning = message.values_at(*REASONING).compact.first
        reasoning ? { 'thinking' => reasoning, **message, 'reasoning_content' => reasoning } : message
      end

      def tag_last(messages)
        content = messages.last&.fetch('content', nil)
        raise ArgumentError, 'continue_final_message requires text content in the last message' \
          unless content.is_a?(String)

        [*messages[0...-1], messages.last.merge('content' => content + CONTINUE_TAG)]
      end

      def cut(text)
        position = text.rindex(CONTINUE_TAG.strip)
        raise ArgumentError, 'The chat template does not include the final message' unless position

        # Szablon, który obciął odstępy za znacznikiem, obciąłby je także za treścią.
        text[position..].start_with?(CONTINUE_TAG) ? text[0...position] : text[0...position].rstrip
      end
    end

    # Format ChatML: <|im_start|>rola\ntreść<|im_end|>\n.
    class ChatML < JinjaTemplate
      SOURCE = <<~'JINJA'
        {%- for message in messages %}
            {{- '<|im_start|>' + message.role + '\n' }}
            {%- if message.role == 'assistant' %}
                {%- generation %}
                {{- message.content + '<|im_end|>' }}
                {%- endgeneration %}
            {%- else %}
                {{- message.content + '<|im_end|>' }}
            {%- endif %}
            {{- '\n' }}
        {%- endfor %}
        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
        {%- endif %}
      JINJA

      def initialize
        super(SOURCE)
      end
    end
  end
end
