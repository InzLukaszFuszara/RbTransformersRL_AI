# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Zbiory liczb jako posortowane, rozłączne odcinki [początek, koniec, początek otwarty, koniec otwarty].
    # Punkt to odcinek o równych końcach. nil oznacza zbiór, którego nie da się tak zapisać.
    module Regions
      ALL = [-Float::INFINITY, Float::INFINITY, true, true].freeze
      private_constant :ALL

      module_function

      def of_set(node)
        case node
        when Group then points(node)
        when Interval then interval(node)
        when SetOperation then combine(node.name, of_set(node.left), of_set(node.right))
        end
      end

      # Zbiór liczb spełniających relację liniową z jedną zmienną albo ciąg takich relacji.
      def of_relation(node)
        relations = node.is_a?(Chain) ? node.relations : [node]
        names = relations.flat_map do |relation|
          Evaluator.variables(relation.left) + Evaluator.variables(relation.right)
        end
        return if names.uniq.length != 1

        regions = relations.map { |relation| solve(relation, names.first) }
        regions.reduce { |left, right| combine(:intersection, left, right) }
      end

      def points(group)
        values = group.items.map { |item| Evaluator.real(item) }
        merge(values.map { |value| [value, value, false, false] }) if group.kind == :set && values.all?
      end

      def interval(node)
        ends = [node.low, node.high].map { |item| Evaluator.real(item) }
        return unless ends.all?

        [[*ends, node.low_open || ends[0].abs == Float::INFINITY,
          node.high_open || ends[1].abs == Float::INFINITY]]
      end

      def combine(name, left, right)
        return unless left && right

        case name
        when :union then merge(left + right)
        when :intersection then intersect(left, right)
        when :difference then intersect(left, complement(right))
        end
      end

      def merge(segments)
        segments.sort_by { |low, _, open, _| [low, open ? 1 : 0] }.each_with_object([]) do |segment, merged|
          last = merged.last
          next merged << segment unless last && touching?(last, segment)

          longer = [last, segment].max_by { |_, high, _, open| [high, open ? 0 : 1] }
          merged[-1] = [last[0], longer[1], last[2], longer[3]]
        end
      end

      def touching?(left, right)
        right[0] < left[1] || (right[0] == left[1] && !(left[3] && right[2]))
      end

      def intersect(left, right)
        merge(left.product(right).filter_map do |one, two|
          low, low_open = [one, two].map { |segment| [segment[0], segment[2] ? 1 : 0] }.max
          high, closed = [one, two].map { |segment| [segment[1], segment[3] ? 0 : 1] }.min
          [low, high, low_open == 1, closed.zero?] if low < high || (low == high && low_open.zero? && closed == 1)
        end)
      end

      def complement(segments)
        segments.reduce([ALL]) do |rest, (low, high, low_open, high_open)|
          intersect(rest, [[-Float::INFINITY, low, true, !low_open], [high, Float::INFINITY, !high_open, true]])
        end
      end

      # Rozwiązuje a * x + b (relacja) 0. Nieliniowość wykrywa trzeci punkt.
      def solve(relation, name)
        zero, one, two = [0r, 1r, 2r].map { |point| difference(relation, { name => point }) || (return nil) }
        slope = one - zero
        return if slope.zero? || (two - one - slope).abs > 1e-9

        half_line(relation.name, -zero / slope, slope.positive?)
      end

      def difference(relation, variables)
        value = Evaluator.call(Call.new(:add, [relation.left, Call.new(:neg, [relation.right])]), variables)
        value if value.is_a?(Rational) || value.is_a?(Float)
      end

      def half_line(name, border, increasing)
        case name
        when :eq then [[border, border, false, false]]
        when :ne then complement([[border, border, false, false]])
        else
          open = %i[lt gt].include?(name)
          upward = %i[gt ge].include?(name) == increasing
          upward ? [[border, Float::INFINITY, open, true]] : [[-Float::INFINITY, border, true, open]]
        end
      end
      private_class_method :points, :interval, :combine, :merge, :touching?, :intersect, :complement, :solve,
                           :difference, :half_line
    end
  end
end
