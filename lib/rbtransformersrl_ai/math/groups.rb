# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    class Parser
      # Wyrażenia w nawiasach: wartość bezwzględna, zbiory, przedziały, krotki i macierze.
      module Groups
        private

        def absolute
          bars = @bars
          @bars = 1
          content = nested { sum }
          @bars = bars
          expect('|')
          Call.new(:abs, [content])
        end

        def set
          return Group.new(:set, []) if accept('\\}')

          Group.new(:set, nested { list { statement } }).tap { expect('\\}') }
        end

        def parentheses(opening)
          bars = @bars
          @bars = nil
          items = nested { list { statement } }
          @bars = bars
          closing = accept(')', ']') || raise(ParseError, 'Expected a closing bracket')
          return items.first if items.length == 1 && opening == '(' && closing == ')'

          bounded(items, opening == '(', closing == ')')
        end

        # Para w nawiasach to przedział, chyba że początek nie jest mniejszy od końca. Dłuższa lista to krotka.
        def bounded(items, low_open, high_open)
          return Group.new(:tuple, items) if items.length != 2
          return Interval.new(*items, low_open, high_open) if increasing?(*items)

          point = !low_open && !high_open && items.uniq.one?
          Group.new(point ? :set : :tuple, items)
        end

        def increasing?(low, high)
          values = [low, high].map { |item| Evaluator.real(item) }
          return SETS.none? { |type| low.is_a?(type) } unless values.all?

          values.first < values.last
        end

        def matrix
          name = environment_name
          raise ParseError, "Unknown environment #{name}" unless name.match?(/\A[pbBv]?matrix\z|\Aarray\z/)

          braces if name == 'array' && value == '{'
          rows = [matrix_row]
          rows << matrix_row while accept('\\\\') && value != '\\end'
          expect('\\end')
          raise ParseError, 'Unclosed matrix' unless environment_name == name

          Matrix.new(rows)
        end

        def matrix_row
          items = [nested { sum }]
          items << nested { sum } while accept('&')
          items
        end

        def environment_name
          expect('{')
          name = +''
          name << advance while kind == :letter
          expect('}')
          name
        end
      end
    end
  end
end
