# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Zamienia szablon na drzewo: listę węzłów [:rodzaj, ...].
    class Parser
      include ExpressionParser

      STATEMENTS = %w[if for set macro generation break continue].freeze

      def initialize(source)
        @tokens = Lexer.new(source).tokens
        @position = 0
      end

      def parse
        nodes = parse_body
        current_type?(:eof) ? nodes : fail_at(following)
      end

      private

      # Czyta węzły do bloku o jednej z nazw stops, zatrzymując się przed tą nazwą.
      def parse_body(*stops)
        nodes = []
        until current_type?(:eof)
          return nodes.tap { advance } if block_start? && stops.include?(following.value)

          break if block_start? && !STATEMENTS.include?(following.value)

          nodes << parse_node
        end
        stops.empty? ? nodes : raise(TemplateError, "Line #{current.line}: expected #{stops.join(' or ')}")
      end

      def parse_node
        token = advance
        return [:data, token.value] if token.type == :data
        return [:print, parse_tuple].tap { finish } if token.value == 'print'

        send(:"parse_#{advance.value}")
      end

      def parse_if
        condition = parse_expression
        finish
        body = parse_body('elif', 'else', 'endif')
        case advance.value
        when 'elif' then [:if, condition, body, [parse_if]]
        when 'else' then [:if, condition, body, parse_last('endif')]
        else [:if, condition, body, []].tap { finish }
        end
      end

      def parse_for
        targets = parse_targets
        accept_name('in') || fail_at(current)
        items = parse_iterable
        condition = parse_expression if accept_name('if')
        fail_at(current) if name?('recursive')
        finish
        body = parse_body('else', 'endfor')
        return [:for, targets, items, condition, body, parse_last('endfor')] if advance.value == 'else'

        [:for, targets, items, condition, body, []].tap { finish }
      end

      # Bez wyrażenia warunkowego, bo if należy tu do pętli.
      def parse_iterable
        first = parse_or
        return first unless operator?(',')

        items = [first]
        items << parse_or while accept(',')
        [:list, items]
      end

      def parse_targets
        accept('(') && wrapped = true
        names = [expect_name]
        names << expect_name while accept(',')
        expect(')') if wrapped
        names
      end

      def parse_set
        name = expect_name
        field = expect_name if accept('.')
        names = [name]
        names << expect_name while accept(',')
        return parse_block_set(name) unless accept('=')

        value = parse_tuple
        finish
        field ? [:set_field, name, field, value] : [:set, names, value]
      end

      def parse_block_set(name)
        content = parse_filters([:captured])
        finish
        [:set_block, name, parse_last('endset'), content]
      end

      def parse_macro
        name = expect_name
        expect('(')
        parameters = parse_items(')') { [expect_name, (parse_expression if accept('='))] }
        finish
        [:macro, name, parameters, parse_last('endmacro')]
      end

      def parse_generation
        finish
        [:generation, parse_last('endgeneration')]
      end

      def parse_break
        finish
        [:break]
      end

      def parse_continue
        finish
        [:continue]
      end

      # Elementy oddzielone przecinkami aż do znaku closing.
      def parse_items(closing)
        items = []
        until accept(closing)
          expect(',') unless items.empty?
          break if accept(closing)

          items << yield
        end
        items
      end

      # Treść bloku razem z jego znacznikiem końcowym.
      def parse_last(stop)
        finish if current_type?(:end)
        parse_body(stop).tap do
          advance
          accept_name(current.value) if stop == 'endmacro' && current_type?(:name)
          finish
        end
      end

      def current
        @tokens[@position]
      end

      def following
        @tokens[@position + 1] || current
      end

      def advance
        current.tap { @position += 1 if @position < @tokens.length - 1 }
      end

      def block_start?
        current.type == :begin && current.value == 'block'
      end

      def current_type?(type)
        current.type == type
      end

      def operator?(value)
        current.type == :operator && current.value == value
      end

      def name?(value)
        current.type == :name && current.value == value
      end

      def accept(value)
        advance if operator?(value)
      end

      def accept_name(value)
        advance if name?(value)
      end

      def expect(value)
        accept(value) || fail_at(current)
      end

      def expect_name
        current_type?(:name) ? advance.value : fail_at(current)
      end

      def finish
        current_type?(:end) ? advance : fail_at(current)
      end

      def fail_at(token)
        raise TemplateError, "Line #{token.line}: unexpected #{token.value ? token.value.inspect : token.type}"
      end
    end
  end
end
