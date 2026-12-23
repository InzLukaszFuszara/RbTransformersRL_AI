# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Rozbiór wyrażenia w LaTeX na drzewo węzłów z nodes.rb.
    class Parser
      RELATIONS = { '=' => :eq, '<' => :lt, '>' => :gt, '\\lt' => :lt, '\\gt' => :gt, '\\le' => :le, '\\leq' => :le,
                    '\\leqslant' => :le, '\\ge' => :ge, '\\geq' => :ge, '\\geqslant' => :ge, '\\ne' => :ne,
                    '\\neq' => :ne, '\\in' => :eq, '\\equiv' => :eq }.freeze
      # Relacje, z których zostaje tylko prawa strona.
      ARROWS = %w[\\approx \\to \\rightarrow \\Rightarrow \\implies].freeze
      SET_OPERATIONS = { '\\cup' => :union, '\\cap' => :intersection, '\\setminus' => :difference }.freeze
      OPERATIONS = { '*' => :mul, '\\cdot' => :mul, '\\times' => :mul, '\\ast' => :mul, '/' => :div, ':' => :div,
                     '\\div' => :div, '\\mod' => :mod, '\\bmod' => :mod }.freeze
      GROUPED_NUMBER = /\A\s*-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*\z/
      MAX_DEPTH = 60
      # Dłuższe wyrażenia nie są wynikami, a mogłyby przepełnić stos.
      MAX_TOKENS = 1000
      private_constant(*constants(false))

      include Atoms
      include Groups

      def self.parse(text)
        text = text.delete(',') if text.match?(GROUPED_NUMBER)
        tokens = Lexer.call(text)
        raise ParseError, 'Too many tokens' if tokens.length > MAX_TOKENS

        variants = tokens.any? { |_, value| %w[\\pm \\mp].include?(value) } ? [1, -1] : [1]
        values = variants.map { |sign| new(tokens, sign).call }
        values.length == 1 ? values.first : Variants.merge(*values)
      end

      # sign: znak podstawiany za \pm.
      def initialize(tokens, sign)
        @tokens = tokens
        @position = 0
        @sign = sign
        @depth = 0
      end

      def call
        items = list { statement }
        raise ParseError, "Unexpected #{value.inspect}" if @position < @tokens.length

        items.length == 1 ? items.first : Group.new(:set, items)
      end

      private

      def kind = @tokens.dig(@position, 0)
      def value = @tokens.dig(@position, 1)

      def advance
        raise ParseError, 'Unexpected end' unless value

        @position += 1
        @tokens[@position - 1][1]
      end

      def accept(*values)
        advance if kind != :word && values.include?(value)
      end

      def expect(text)
        accept(text) || raise(ParseError, "Expected #{text}, got #{value.inspect}")
      end

      def nested
        @depth += 1
        raise ParseError, 'Too many nested groups' if @depth > MAX_DEPTH

        yield.tap { @depth -= 1 }
      end

      def list
        items = [yield]
        items << yield while accept(',', ';')
        items
      end

      # Wyrażenie albo ciąg relacji.
      def statement
        sides = [set_expression]
        names = []
        while value && (RELATIONS.key?(value) || ARROWS.include?(value))
          name = RELATIONS[advance]
          unless name
            sides = []
            names = []
          end
          names << name if name
          sides << set_expression
        end
        relations(names, sides)
      end

      def relations(names, sides)
        return sides.first if names.empty?

        relations = names.zip(sides.each_cons(2)).map { |name, pair| Relation.new(name, *pair) }
        relations.length > 1 ? Chain.new(relations) : relations.first
      end

      def set_expression
        left = sum
        while (operator = accept(*SET_OPERATIONS.keys))
          left = SetOperation.new(SET_OPERATIONS[operator], left, sum)
        end
        left
      end

      def sum
        left = signed { product }
        while (sign = accept('+', '-', '\\pm', '\\mp'))
          right = product
          left = Call.new(:add, [left, negative?(sign) ? negate(right) : right])
        end
        left
      end

      # Znaki przed wyrażeniem z bloku.
      def signed(&)
        sign = accept('+', '-', '\\pm', '\\mp')
        return yield unless sign

        operand = signed(&)
        negative?(sign) ? negate(operand) : operand
      end

      def negative?(sign)
        { '-' => true, '\\pm' => @sign.negative?, '\\mp' => @sign.positive? }.fetch(sign, false)
      end

      def negate(operand)
        operand.is_a?(Num) ? operand.with(value: -operand.value) : Call.new(:neg, [operand])
      end

      def product
        left = implicit_product
        while (operator = accept(*OPERATIONS.keys))
          left = Call.new(OPERATIONS[operator], [left, signed { implicit_product }])
        end
        left
      end

      # Czynniki bez znaku mnożenia wiążą mocniej niż dzielenie: 1/2x to 1/(2x).
      def implicit_product
        first = power
        factors = [first]
        factors << power while factor?
        return Call.new(:add, factors) if factors.length == 2 && mixed_number?(*factors)

        factors.reduce { |left, right| Call.new(:mul, [left, right]) }
      end

      def factor?
        case kind
        when :number, :letter, :word then true
        when :command then Atoms.start?(value)
        else ['(', '\\{', '{'].include?(value) || (value == '|' && !@bars&.positive?)
        end
      end

      # 1\frac{1}{2} to jeden i pół.
      def mixed_number?(whole, fraction)
        whole.is_a?(Num) && whole.integer? && fraction.is_a?(Call) && fraction.name == :fraction &&
          fraction.args.all? { |part| part.is_a?(Num) && part.integer? }
      end

      def power
        base = postfix(atom)
        while accept('^')
          return base if degrees?

          base = postfix(Call.new(:pow, [base, exponent]))
        end
        base
      end

      def postfix(operand)
        while (mark = accept('!', '%', '\\degree', '\\circ'))
          operand = Call.new(:factorial, [operand]) if mark == '!'
          operand = Call.new(:percent, [operand]) if mark == '%'
        end
        operand
      end

      # Stopnie nie zmieniają wartości: 90^\circ to 90.
      def degrees?
        return true if accept('\\circ', '\\degree')
        return false unless @tokens[@position, 3].map(&:last) == ['{', '\\circ', '}']

        @position += 3
      end

      def exponent
        value == '{' ? braces : signed { atom }
      end

      def braces
        expect('{')
        nested { sum_or_list }.tap { expect('}') }
      end

      def sum_or_list
        items = list { statement }
        items.length == 1 ? items.first : Group.new(:set, items)
      end
    end
  end
end
