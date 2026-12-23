# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Składnia wyrażeń. Węzły drzewa to tablice [:rodzaj, ...], które wykonuje Evaluator.
    module ExpressionParser
      COMPARISONS = %w[== != < > <= >=].freeze
      CONSTANTS = { 'true' => true, 'True' => true, 'false' => false, 'False' => false,
                    'none' => nil, 'None' => nil }.freeze
      # Działania dwuargumentowe od najsłabiej wiążących.
      BINARY = [%w[+ -], %w[~], %w[* / // %], %w[**]].freeze

      private

      # Wyrażenie albo krotka bez nawiasów.
      def parse_tuple
        first = parse_expression
        return first unless operator?(',')

        items = [first]
        items << parse_expression while accept(',') && !current_type?(:end)
        [:list, items]
      end

      def parse_expression
        value = parse_or
        while accept_name('if')
          condition = parse_or
          other = accept_name('else') ? parse_expression : [:constant, Undefined.new('else')]
          value = [:condition, condition, value, other]
        end
        value
      end

      def parse_or
        left = parse_and
        left = [:or, left, parse_and] while accept_name('or')
        left
      end

      def parse_and
        left = parse_not
        left = [:and, left, parse_not] while accept_name('and')
        left
      end

      def parse_not
        accept_name('not') ? [:not, parse_not] : parse_comparison
      end

      def parse_comparison
        first = parse_binary
        pairs = []
        while (operator = comparison)
          pairs << [operator, parse_binary]
        end
        pairs.empty? ? first : [:compare, first, pairs]
      end

      def comparison
        return advance.value if current.type == :operator && COMPARISONS.include?(current.value)
        return 'in' if accept_name('in')
        return unless name?('not') && following.type == :name && following.value == 'in'

        2.times { advance }
        'not in'
      end

      def parse_binary(level = 0)
        operators = BINARY[level]
        return parse_unary unless operators

        left = parse_binary(level + 1)
        while current.type == :operator && operators.include?(current.value)
          left = [:binary, advance.value, left, parse_binary(level + 1)]
        end
        left
      end

      # Minus wiąże mocniej niż filtr: -1|abs to (-1)|abs.
      def parse_unary(filters: true)
        node = if accept('-') then [:negative, parse_unary(filters: false)]
               elsif accept('+') then parse_unary(filters: false)
               else parse_postfix(parse_primary)
               end
        filters ? parse_filters(node) : node
      end

      def parse_primary
        token = advance
        case token.type
        when :string then [:constant, parse_adjacent_strings(token.value)]
        when :number then [:constant, token.value]
        when :name then CONSTANTS.key?(token.value) ? [:constant, CONSTANTS[token.value]] : [:name, token.value]
        else parse_brackets(token)
        end
      end

      def parse_adjacent_strings(text)
        text += advance.value while current_type?(:string)
        text
      end

      def parse_brackets(token)
        case token.value
        when '[' then [:list, parse_items(']') { parse_expression }]
        when '{' then [:dict, parse_items('}') { [parse_expression, expect(':') && parse_expression] }]
        when '(' then parse_group
        else fail_at(token)
        end
      end

      def parse_group
        return [:list, []] if accept(')')

        first = parse_expression
        return first if accept(')')

        expect(',')
        [:list, [first, *parse_items(')') { parse_expression }]]
      end

      def parse_postfix(node)
        loop do
          node = if accept('.') then parse_attribute(node)
                 elsif accept('[') then parse_subscript(node)
                 elsif operator?('(') then [:call, node, *parse_arguments]
                 else return node
                 end
        end
      end

      def parse_attribute(node)
        current_type?(:number) ? [:item, node, [:constant, advance.value]] : [:attribute, node, expect_name]
      end

      def parse_subscript(node)
        parts = [slice_part]
        parts << slice_part while accept(':')
        expect(']')
        parts.length == 1 ? [:item, node, parts.first || fail_at(current)] : [:slice, node, *parts]
      end

      def slice_part
        parse_expression unless operator?(':') || operator?(']')
      end

      # Zwraca listę argumentów i listę par [nazwa, wyrażenie].
      def parse_arguments
        return [[], []] unless accept('(')

        arguments = parse_items(')') { parse_argument }
        arguments.partition { |kind, _| kind != :named }.then { |plain, named| [plain, named.map { _1.drop(1) }] }
      end

      # nazwa=wartosc, *lista, **slownik (bez nazwy) albo zwykłe wyrażenie.
      def parse_argument
        return [:splat, parse_expression] if accept('*')
        return [:named, nil, parse_expression] if accept('**')
        return parse_expression unless current_type?(:name) && following.type == :operator && following.value == '='

        name = expect_name
        expect('=')
        [:named, name, parse_expression]
      end

      def parse_filters(node)
        loop do
          node = if accept('|') then [:filter, node, expect_name, *parse_arguments]
                 elsif accept_name('is') then parse_test(node)
                 elsif operator?('(') then [:call, node, *parse_arguments]
                 else return node
                 end
        end
      end

      def parse_test(node)
        negated = accept_name('not')
        name = expect_name
        arguments = if operator?('(') then parse_arguments.first
                    elsif test_argument? then [parse_postfix(parse_primary)]
                    else []
                    end
        test = [:test, node, name, arguments]
        negated ? [:not, test] : test
      end

      # Argument testu bez nawiasów, np. x is sameas none.
      def test_argument?
        case current.type
        when :string, :number then true
        when :name then !%w[else or and is if in not].include?(current.value)
        when :operator then %w([ {).include?(current.value)
        end
      end
    end
  end
end
