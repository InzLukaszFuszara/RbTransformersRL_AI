# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Wczytany szablon, którego można używać wielokrotnie.
    class Template
      # text: wynik, spans: przedziały znaków z bloków generation.
      Result = Struct.new(:text, :spans)

      # Początek bloku zaznaczającego odpowiedź asystenta.
      GENERATION = /\{%-?\s*generation\s*-?%\}/

      attr_reader :source

      def initialize(source)
        @source = source
        @nodes = Parser.new(source).parse
      end

      # variables: Hash nazwa => wartość. Klucze i wartości będące symbolami stają się napisami.
      def render(variables = {})
        evaluator = Evaluator.new(Globals::FUNCTIONS.merge(plain(variables)))
        evaluator.run(@nodes)
        Result.new(evaluator.output, evaluator.spans)
      rescue NoMethodError, TypeError, ArgumentError => e
        # Zły typ lub liczba argumentów metody albo filtra użytego w szablonie.
        raise TemplateError, e.message
      end

      private

      # Szablon widzi tylko proste typy, więc nie może wywołać metod innych obiektów.
      def plain(value)
        case value
        when nil, true, false, Integer, Float, String then value
        when Symbol then value.to_s
        when Array then value.map { |item| plain(item) }
        when Hash then value.to_h { |key, item| [plain(key), plain(item)] }
        else "<#{value.class}>"
        end
      end
    end
  end
end
