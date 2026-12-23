# frozen_string_literal: true

require 'timeout'

module RbTransformersRLAI
  module MathAnswer
    # Wzorce miejsc, w których stoi wynik (math_verify/parser.py). Mniejszy priorytet jest sprawdzany wcześniej.
    module Patterns
      # Najdłuższy czas dopasowania jednego wzorca w sekundach.
      TIMEOUT = 5
      # Ruby 3.1 nie ma limitu czasu w Regexp, więc pilnuje go Timeout.
      REGEXP_TIMEOUT = Regexp.respond_to?(:timeout)
      TimeoutError = REGEXP_TIMEOUT ? Regexp::TimeoutError : Timeout::Error
      NUMBER = '(?<!\d)(?:(?<integer1>-?[1-9]\d{0,2}(?:[ ,]\d{3})+)(?<decimal1>\.\d+)?|' \
               '(?<integer2>-?\d+)(?<decimal2>[.,]\d+)|(?<decimal3>\.\d+)|(?<integer3>-?\d+))' \
               '(?<percent>\s*(?:%|[Pp]ercent|\s*[Pp]ercentage|\s*[Pp]ct))?'
      OPERATORS = '\+\-\*×\/\^\(\)÷'
      EXPRESSION = "(?<expr>-?\\(?-?\\d[\\d.\\s#{OPERATORS}]*[#{OPERATORS}][\\d.\\s#{OPERATORS}]+\\)?)".freeze
      BEFORE = '(?:\A|\s|=)(?:\*\*)?'
      AFTER = '(?:\*\*)?(?:[.,:\s)$]|\z)'
      CURRENCY = '[$€£¥₹₽₪₩₫฿₡₺₴₦]?'
      PLAIN = ["(?:#{BEFORE}#{EXPRESSION}#{AFTER})", "(?:#{BEFORE}#{CURRENCY}#{NUMBER})"].freeze
      # Środowiska LaTeX: [początek, dozwolony znak, koniec].
      ENVIRONMENTS = [
        ['(?<!\\\\)\$\$', '(?:[^$]|\$(?!\$))', '(?<!\\\\)\$\$'],
        ['(?<!\\\\)\\\\\[', '(?:[^\\\\]|\\\\(?!\]))', '(?<!\\\\)\\\\\]'],
        ['(?<!\\\\|\d)\$', '(?:\\\\[$]|[^\n$])', '(?<!\\\\)\$'],
        ['(?<!\\\\)\\\\\(', '(?:[^\\\\\n]|\\\\(?!\)))', '(?<!\\\\)\\\\\)'],
        ['\s\[', '[^\n\]\[]', '\]\s']
      ].freeze
      FRACTION = '-?\\\\frac\{-?\d+(?:[.,]\d+)?\}\{-?\d+(?:[.,]\d+)?\}'
      # Wyrażenia wymienione po kolei: pierwsze i do 5 następnych.
      FOLLOWING = 5
      private_constant(*(constants(false) - [:TimeoutError]))

      module_function

      # Tablica [priorytet, wzorzec, rodzaj], rodzaj to :latex, :boxed albo :plain.
      def solution
        @solution ||= latex + anchored("(?:#{PLAIN.join('|')})", :plain, gap: '(?:.{0,100}=\s*|.{0,50}?)',
                                                                         tail: '(?!\s*=)') +
                      boxed(50) + [[300, compile(sequence), :latex]] + PLAIN.map { |body| [300, compile(body), :plain] }
      end

      def answer
        @answer ||= boxed(0) + latex
      end

      def latex
        anchored(sequence, :latex, options: Regexp::MULTILINE)
      end

      # Wynik po słowach "final answer is" albo "answer".
      def anchored(body, kind, gap: '.{0,50}?', tail: '', options: 0)
        [[0, "(?i:final answer is):?\\s*#{body}\\.?\\s?I hope"], [50, "(?i:final answer.{0,100}?)\\s+is:?\\s*#{body}"],
         [100, "(?i:answer):#{gap}#{body}#{tail}"], [200, "(?i:answer)#{gap}#{body}#{tail}"]].map do |priority, source|
          [priority, compile(source, options), kind]
        end
      end

      def boxed(priority)
        [[priority, compile(sequence(boxed: true)), :latex],
         [priority, compile('(?<first_box>\\\\boxed\{.+\})'), :boxed]]
      end

      def sequence(boxed: false)
        following = (1..FOLLOWING).map { |index| "(?:\\s*(?:,?and|,?or|,)\\s*#{environment("next#{index}", boxed)})?" }
        environment('first', boxed) + following.join
      end

      def environment(prefix, boxed)
        bodies = ENVIRONMENTS.each_with_index.map do |(start, character, finish), index|
          content = boxed ? "#{character}*?\\\\boxed\\{#{character}+?\\}#{character}*?" : "#{character}+?"
          "#{start}(?<#{prefix}_#{index}>#{content})#{finish}"
        end
        bodies << "(?<#{prefix}_fraction>#{FRACTION})" unless boxed
        "(?:(?:#{bodies.join('|')})\\s*(?<#{prefix}_percent>\\\\?%|[Pp]ercentage|[Pp]ercent|[Pp]ct)?)"
      end

      def compile(source, options = Regexp::MULTILINE)
        REGEXP_TIMEOUT ? Regexp.new(source, options, timeout: TIMEOUT) : Regexp.new(source, options)
      end

      def match(pattern, text, position)
        return pattern.match(text, position) if REGEXP_TIMEOUT

        Timeout.timeout(TIMEOUT) { pattern.match(text, position) }
      end
      private_class_method :latex, :anchored, :boxed, :sequence, :environment, :compile
    end
  end
end
