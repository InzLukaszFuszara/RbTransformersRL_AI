# frozen_string_literal: true

require 'strscan'

module RbTransformersRLAI
  module MathAnswer
    # Dzieli LaTeX na pary [rodzaj, wartość]: :number, :letter, :command, :word (z \text{}) i :operator.
    module Lexer
      IGNORED = /\s+|~|\\[,;:! ]|\\(?:quad|qquad|limits|displaystyle|left\.|right\.)(?![a-zA-Z])|'|\\prime(?![a-zA-Z])/
      NUMBER = /\d+(?:\.\d+)?|\.\d+/
      WORD = /\\(?:text|mbox|operatorname)\s*\{([^{}]*)\}/
      # Dłuższe zapisy najpierw.
      OPERATOR = %r{<=|>=|!=|\*\*|\\[{}|%]|[-+*/^_=<>()\[\]{}|!%,;:&×÷°−]}
      SYMBOLS = { '<=' => '\\le', '>=' => '\\ge', '!=' => '\\ne', '**' => '^', '×' => '*', '÷' => '/', '−' => '-',
                  '°' => '\\degree', '\\%' => '%', '\\|' => '|' }.freeze
      private_constant :IGNORED, :NUMBER, :WORD, :OPERATOR, :SYMBOLS

      module_function

      def call(text)
        scanner = StringScanner.new(text)
        tokens = []
        until scanner.eos?
          next if scanner.skip(IGNORED)

          tokens << token(scanner)
        end
        tokens
      end

      def token(scanner)
        if scanner.scan(NUMBER) then [:number, scanner.matched]
        elsif scanner.scan(WORD) then [:word, scanner[1].downcase.gsub(/[\s()]/, '')]
        elsif scanner.skip(/\\\\/) then [:operator, '\\\\']
        elsif scanner.scan(OPERATOR) then operator(scanner.matched)
        elsif scanner.scan(/\\[a-zA-Z]+/) then [:command, scanner.matched]
        elsif scanner.scan(/\p{L}/) then [:letter, scanner.matched]
        else raise ParseError, "Unexpected #{scanner.getch.inspect}"
        end
      end

      def operator(text)
        text = SYMBOLS.fetch(text, text)
        [text.match?(/\A\\[a-z]/) ? :command : :operator, text]
      end
      private_class_method :token, :operator
    end
  end
end
