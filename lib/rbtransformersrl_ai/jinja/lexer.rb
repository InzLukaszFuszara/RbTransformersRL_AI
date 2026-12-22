# frozen_string_literal: true

require 'strscan'

module RbTransformersRLAI
  module Jinja
    # Element składni: type to :data, :begin (value: 'print' lub 'block'), :end, :name, :string, :number, :operator
    # albo :eof.
    Token = Struct.new(:type, :value, :line)

    # Dzieli szablon na elementy składni. Usuwa odstępy jak trim_blocks i lstrip_blocks.
    class Lexer
      OPENING = /\{\{|\{%|\{#/
      OPERATORS = %r{\*\*|//|==|!=|<=|>=|[-+*/%~|.,:()\[\]{}<>=]}
      STRING = /'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"/m
      NUMBER = /\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?/
      ESCAPE = /\\(?:x(\h{2})|u(\h{4})|U(\h{8})|(.))/m
      SPECIAL = { 'n' => "\n", 't' => "\t", 'r' => "\r", '0' => "\0", 'a' => "\a", 'b' => "\b", 'f' => "\f",
                  'v' => "\v", "\n" => '' }.freeze
      NESTING = { '(' => 1, '[' => 1, '{' => 1, ')' => -1, ']' => -1, '}' => -1 }.freeze
      CLOSING = { 'print' => /[-+]?\}\}/, 'block' => /[-+]?%\}/ }.freeze

      def initialize(source)
        @scanner = StringScanner.new(source.gsub(/\r\n?/, "\n").delete_suffix("\n"))
        @line = 1
        @line_start = true
        @tokens = []
      end

      def tokens
        read_part until @scanner.eos?
        add(:eof)
      end

      private

      def read_part
        text = @scanner.scan_until(OPENING)
        return read_data(@scanner.rest.tap { @scanner.terminate }) unless text

        opening = text[-2..]
        read_data(text[0...-2], opening, @scanner.scan(/[-+]/))
        @line += text.count("\n")
        if opening == '{#'
          skip_comment
        else
          read_tag(opening == '{{' ? 'print' : 'block')
        end
      end

      def read_data(text, opening = nil, sign = nil)
        text = text.rstrip if sign == '-'
        text = strip_indent(text) if sign.nil? && ['{%', '{#'].include?(opening)
        add(:data, text) unless text.empty?
      end

      # lstrip_blocks: usuwa wcięcie, jeśli przed znacznikiem nie ma w wierszu nic innego.
      def strip_indent(text)
        start = (text.rindex("\n") || -1) + 1
        return text if start.zero? && !@line_start

        text[start..].match?(/\A\s*\z/) ? text[0...start] : text
      end

      def skip_comment
        text = @scanner.scan_until(/#\}/) || fail_with('unclosed comment')
        @line += text.count("\n")
        skip_space(text[-3], trim: true)
      end

      def read_tag(kind)
        add(:begin, kind)
        depth = 0
        until depth.zero? && @scanner.check(CLOSING.fetch(kind))
          skip_line_breaks
          next if depth.zero? && @scanner.check(CLOSING.fetch(kind))

          token = read_token
          depth += NESTING.fetch(token.value, 0) if token.type == :operator
        end
        add(:end)
        skip_space(@scanner.scan(CLOSING.fetch(kind))[0], trim: kind == 'block')
      end

      # Odstępy za znacznikiem: "-" usuwa wszystkie, a trim_blocks jeden koniec wiersza.
      def skip_space(sign, trim:)
        pattern = sign == '-' ? /\s*/ : /\n?/
        skipped = sign == '-' || (trim && sign != '+') ? @scanner.scan(pattern) : ''
        @line += skipped.count("\n")
        @line_start = skipped.end_with?("\n")
      end

      def skip_line_breaks
        @line += @scanner.scan(/\s*/).count("\n")
      end

      def read_token
        if (text = @scanner.scan(STRING)) then add(:string, unescape(text[1...-1]))
        elsif (text = @scanner.scan(NUMBER)) then add(:number, number(text))
        elsif (text = @scanner.scan(/[[:alpha:]_][[:alnum:]_]*/)) then add(:name, text)
        elsif (text = @scanner.scan(OPERATORS)) then add(:operator, text)
        else fail_with("unexpected #{@scanner.eos? ? 'end of template' : @scanner.getch.inspect}")
        end
        @tokens.last
      end

      def number(text)
        text = text.delete('_')
        text.match?(/[.eE]/) ? text.to_f : text.to_i
      end

      def unescape(text)
        text.gsub(ESCAPE) do
          code = Regexp.last_match(1) || Regexp.last_match(2) || Regexp.last_match(3)
          char = Regexp.last_match(4)
          if code
            [code.hex].pack('U')
          else
            SPECIAL.fetch(char) { %w[\\ ' "].include?(char) ? char : "\\#{char}" }
          end
        end
      end

      def add(type, value = nil)
        @tokens << Token.new(type, value, @line)
      end

      def fail_with(reason)
        raise TemplateError, "Line #{@line}: #{reason}"
      end
    end
  end
end
