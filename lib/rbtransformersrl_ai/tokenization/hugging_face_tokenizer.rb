# frozen_string_literal: true

require 'fileutils'
require 'json'

module RbTransformersRLAI
  module Tokenization
    # Tokenizer z pliku tokenizer.json. Wymaga gemu tokenizers.
    #
    #   HuggingFaceTokenizer.from_pretrained('katalog-modelu')
    #   HuggingFaceTokenizer.from_file('tokenizer.json', eos_token: '<|im_end|>')
    class HuggingFaceTokenizer < Base
      FILE = 'tokenizer.json'
      SETTINGS_FILE = 'tokenizer_config.json'
      TEMPLATE_FILE = 'chat_template.jinja'

      class << self
        # Wczytuje tokenizer.json. Pozostałe argumenty jak w new.
        def from_file(path, **options)
          require 'tokenizers'
          new(::Tokenizers::Tokenizer.from_file(path.to_s), **options)
        end

        # Wczytuje tokenizer, tokeny specjalne i szablon rozmowy z katalogu modelu Hugging Face.
        # Argumenty options zastępują wartości z plików.
        def from_pretrained(directory, **options)
          settings = JSON.parse(File.read(File.join(directory, SETTINGS_FILE), encoding: 'UTF-8'))
          tokens = settings.select { |name, value| name.end_with?('_token') && value }
          tokens = tokens.to_h { |name, value| [name.to_sym, value.is_a?(Hash) ? value['content'] : value] }
          tokens = tokens.select { |_, value| value.is_a?(String) }
          source = template_source(directory, settings)
          template = ChatTemplates::JinjaTemplate.new(source, **tokens) if source
          from_file(File.join(directory, FILE), settings: settings, chat_template: template,
                                                **tokens.slice(:eos_token, :pad_token), **options)
        end

        private

        # Nowsze zapisy mają szablon w osobnym pliku, a starsze w ustawieniach, czasem jako listę nazwanych.
        def template_source(directory, settings)
          file = File.join(directory, TEMPLATE_FILE)
          return File.read(file, encoding: 'UTF-8') if File.file?(file)

          source = settings['chat_template']
          return source unless source.is_a?(Array)

          source.find { |template| template['name'] == 'default' }&.fetch('template')
        end
      end

      # tokenizer: obiekt Tokenizers::Tokenizer, settings: treść tokenizer_config.json zachowywana przy zapisie.
      def initialize(tokenizer, settings: {}, **options)
        super(**options)
        @tokenizer = tokenizer
        @settings = settings
      end

      # Zapisuje pliki, które wczytuje from_pretrained i AutoTokenizer z Transformers.
      def save_pretrained(directory)
        FileUtils.mkdir_p(directory)
        @tokenizer.save(File.join(directory, FILE))
        settings = { 'tokenizer_class' => 'PreTrainedTokenizerFast', **@settings.except('chat_template'),
                     'eos_token' => eos_token, 'pad_token' => pad_token }
        File.write(File.join(directory, SETTINGS_FILE), JSON.pretty_generate(settings))
        template = File.join(directory, TEMPLATE_FILE)
        chat_template ? File.write(template, chat_template.source) : FileUtils.rm_f(template)
      end

      def vocab_size
        @tokenizer.vocab_size
      end

      def special_token_ids
        @tokenizer.added_tokens_decoder.keys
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
