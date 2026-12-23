# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Porządkuje zapis LaTeX przed rozbiorem. Reguły pochodzą z latex2sympy2_extended/math_normalization.py.
    module Normalizer
      UNITS = [
        'integerpoint', 'feet', 'sue', 'digit', 'pound', 'meal', 'edge', 'student', 'children ticket', 'multiple',
        'east', 'degree', 'mph', 'kmph', 'ft', 'm square', ' m east', 'sq m', 'deg', 'mile', 'q .', 'monkey', 'prime',
        'ratio', 'profit of rs', 'rd', 'o', 'gm', 'p . m', 'lb', 'tile', 'per', 'dm', 'lt', 'gain', 'ab', 'way', 'west',
        'a .', 'b .', 'c .', 'd .', 'e .', 'f .', 'g .', 'h .', 't', 'h', 'no change', 'men', 'soldier', 'pie', 'bc',
        'excess', 'st', 'inches', 'noon', 'cent', 'by', 'gal', 'kmh', 'c', 'acre', 'rise', 'a . m', 'th', 'π r 2', 'sq',
        'mark', 'l', 'toy', 'coin', 'sq . m', 'gallon', '° f', 'profit', 'minw', 'yr', 'women', 'am', 'pm', 'hr',
        'cu cm', 'square', 'are', 'rupee', 'rounds', 'cubic', 'cc', 'mtr', 's', 'ohm', 'number', 'day', 'hour',
        'minute', 'min', 'second', 'man', 'woman', 'sec', 'cube', 'mt', 'sq inch', 'mp', '∏ cm ³', 'hectare', 'more',
        'unit', 'cu . m', 'cm 2', 'rs .', 'rs', 'kg', 'g', 'month', 'km', 'm', 'cm', 'mm', 'apple', 'liter', 'loss',
        'yard', 'pure', 'year', 'increase', 'decrease', 'd', 'less', 'Surface', 'litre', 'pi sq m', 's .', 'metre',
        'meter', 'inch'
      ].freeze
      UNIT = /(\d|\}|\s)\s*(?:#{UNITS.join('|')})(?:s|es)?\s*\z/
      TEXT_UNIT = /\\(?:text|mbox)\{.*?\}(?:\^\d|\{\^\d\})?\z/
      DELIMITER = /\\m?(?:left|right)
                   (?=\\[{}|]|[{}|\[\]()]|\\(?:[lr]?brace|[lr]?brack|[lr]?vert|[lr]ceil|[lr]floor|[lr]angle))/x
      REMOVED = /\\mathrm\{th\}|\\!\s*|\\text\s*\{\s*\}|\\\$|\$|(?<!\\)["']|\\displaystyle/
      REPLACEMENTS = [
        [/\\math(?:rm|it|bf)/, '\\text'], [/\\text(?:normal|bf|it|rm)/, '\\text'], [/\\[dtc]frac/, '\\frac'],
        [/\s\./, ' 0.'], [/\{\./, '{0.'], [/~=/, '\\approx'], [/\s*\{\s*,\s*\}/, ','],
        [/,?\s*\\text\{\s*(?:and|or)\s*\}/, ','], [/(?<![a-zA-Z]),?\s*(?:and|or)(?![a-zA-Z])/, ','],
        [/(?<!\\)\\\s/, ' '], [/,?\\ldots/, ' '], [/\\text\{(?:percentage|percent|pct)\}/, '%'],
        [/\s*\b(?:percentage|percent|pct)\b/, '\\%'], [/(?<!\\)inf(?:inity)?/, '\\infty'], [/ sqrt/, '\\sqrt']
      ].freeze
      MALFORMED = [
        [/\^\s?\((.*?)\)/, '^{\1}'], [/sqrt\s?\((.*?)\)/, 'sqrt{\1}'], [/\\frac\s?(\d)\s?(\d+)/, '\\frac{\1}{\2}'],
        [/\\log_\s?(\d)\s?(\d+)/, '\\log_{\1}{\2}'], [/\\frac\s?\{(.*?)\}\s?(\d)/, '\\frac{\1}{\2}'],
        [/\\frac\s?(\d)\s?\{(.*?)\}/, '\\frac{\1}{\2}'], [/\\sqrt\s?(\w)/, '\\sqrt{\1}'],
        [/(?<!\\)sqrt\{/, '\\sqrt{']
      ].freeze
      private_constant :UNITS, :UNIT, :TEXT_UNIT, :DELIMITER, :REMOVED, :REPLACEMENTS, :MALFORMED

      module_function

      # repair: czy naprawiać skróty, np. \frac12? boxed: patrz Boxes.extract.
      def call(text, repair:, boxed: :all)
        text = without_units(basic(Boxes.extract(text, boxed)))
        text = "0#{text}" if repair && text.start_with?('.')
        text = replace_all(text, MALFORMED) if repair
        text.strip
      end

      def basic(text)
        text = text.gsub('\mathrm{T}', 'T').gsub('\mathrm{d}', 'd').gsub(DELIMITER, '').gsub(REMOVED, '')
        text = replace_all(text, REPLACEMENTS).tr("\n\t", '  ')
        text.include?('matrix') ? text : text.gsub(/\\\\(?=[a-zA-Z])/) { '\\' }
      end

      # Jednostki na końcu wyrażenia nie zmieniają wyniku.
      def without_units(text)
        [TEXT_UNIT, UNIT, UNIT].reduce(text) do |current, pattern|
          shorter = current.sub(pattern) { Regexp.last_match(1) }.strip
          shorter.empty? ? current : shorter
        end
      end

      def replace_all(text, rules)
        rules.reduce(text) do |current, (pattern, replacement)|
          current.gsub(pattern) do
            groups = Regexp.last_match
            replacement.gsub(/\\[12]/) { |reference| groups[reference[1].to_i] }
          end
        end
      end
      private_class_method :basic, :without_units, :replace_all
    end

    # Zawartość \boxed{...} i \fbox{...}.
    module Boxes
      COMMAND = /\\(?:boxed|fbox)\s*/
      SEPARATOR = /\b(?:and|or)\b|,|;/
      private_constant :COMMAND, :SEPARATOR

      module_function

      # Łączy przecinkami wszystkie ramki albo, dla mode: :last, ostatnią i te, które wymieniono tuż przed nią.
      # Tekst bez ramek zwraca bez zmian.
      def extract(text, mode)
        found = boxes(text)
        return text if found.empty?

        found = connected(text, found) if mode == :last
        found.map(&:first).chunk_while { |one, two| one == two }.map(&:first).join(',')
      end

      # Tablica [zawartość, początek, koniec]. Ramka bez zamknięcia sięga końca tekstu.
      def boxes(text)
        found = []
        position = 0
        while (match = COMMAND.match(text, position))
          position = match.end(0)
          finish = text[position] == '{' ? closing(text, position) : nil
          found << [finish ? text[(position + 1)...finish].strip : text[position..], match.begin(0),
                    finish || text.length]
          position = found.last.last
        end
        found
      end

      def closing(text, start)
        depth = 0
        (start...text.length).find do |index|
          depth += { '{' => 1, '}' => -1 }.fetch(text[index], 0)
          depth.zero?
        end
      end

      def connected(text, found)
        found.reverse.slice_when { |later, earlier| !neighbours?(text, earlier, later) }.first.reverse
      end

      def neighbours?(text, earlier, later)
        between = text[(earlier[2] + 1)...later[1]].to_s
        between.length < 10 || (between.length < 70 && earlier[0] != later[0] && between.match?(SEPARATOR))
      end
      private_class_method :boxes, :closing, :connected, :neighbours?
    end
  end
end
