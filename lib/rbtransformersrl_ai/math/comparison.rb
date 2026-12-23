# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Równość rozwiązania i odpowiedzi (math_verify/grader.py).
    module Comparison
      # Liczba miejsc po kropce porównywana, gdy jedna z liczb jest dziesiętna.
      DIGITS = 6
      TOLERANCE = 1e-12
      # Wartości zmiennych, dla których porównywane są wyrażenia. Obejmują liczby ujemne i ułamki.
      POINTS = 6
      FLIPPED = { eq: :eq, ne: :ne, lt: :gt, gt: :lt, le: :ge, ge: :le }.freeze
      private_constant :DIGITS, :TOLERANCE, :POINTS, :FLIPPED

      module_function

      # Kolejność ma znaczenie: relację w gold można porównać z przedziałem w answer, ale nie odwrotnie.
      def equal?(gold, answer)
        gold, answer = right_sides(gold, answer)
        return true if gold == answer
        return relations?(gold, answer) if relation?(gold) && relation?(answer)
        return same_regions?(Regions.of_relation(gold), Regions.of_set(answer)) if relation?(gold) && set?(answer)

        values?(gold, answer)
      end

      def values?(gold, answer)
        nodes = [gold, answer]
        return sets?(gold, answer) if nodes.any? { |node| set?(node) }
        return symbols?(gold, answer) if nodes.any?(Sym)
        return matrices?(gold, answer) if nodes.any?(Matrix)

        nodes.none? { |node| relation?(node) } && numbers?(gold, answer)
      end

      # Porównuje x = 5 z samym 5. Z ciągu x = 2 + 3 = 5 zostają skrajne części.
      def right_sides(gold, answer)
        gold, answer = [gold, answer].map { |node| assignment?(node) ? ends(node) : node }
        if equation?(answer) && !equation?(gold)
          answer = last(answer).right
        elsif assignment?(gold) && !equation?(answer)
          gold = last(gold).right
        end
        [gold, answer]
      end

      def relation?(node) = node.is_a?(Relation) || node.is_a?(Chain)
      def set?(node) = SETS.any? { |type| node.is_a?(type) }
      def list(node) = node.is_a?(Chain) ? node.relations : [node]
      def last(node) = list(node).last

      def equation?(node)
        relation?(node) && list(node).all? { |relation| relation.name == :eq }
      end

      def assignment?(node) = equation?(node) && name?(list(node).first.left)

      # Zmienna, iloczyn zmiennych, np. f(x), albo para zmiennych.
      def name?(node)
        case node
        when Sym then true
        when Call then %i[mul div fraction].include?(node.name) && node.args.all? { |arg| name?(arg) }
        when Group then node.items.any? && node.items.all? { |item| name?(item) }
        when Interval then name?(node.low) && name?(node.high)
        else false
        end
      end

      def ends(node) = Relation.new(:eq, list(node).first.left, last(node).right)

      def relations?(gold, answer)
        pairs = [list(gold), list(answer)]
        return false if pairs.map(&:length).uniq.length > 1 || gold.class != answer.class

        pairs.first.zip(pairs.last).all? { |one, two| same_relation?(one, two) }
      end

      def same_relation?(gold, answer)
        same = gold.name == answer.name
        return true if same && in_order?([gold.left, gold.right], [answer.left, answer.right])

        one = difference(gold)
        two = difference(answer)
        return true if same && numbers?(one, two)
        return true if FLIPPED[gold.name] == answer.name && numbers?(one, Call.new(:neg, [two]))

        same && gold.name == :eq && proportional?(one, two)
      end

      def difference(relation)
        Call.new(:add, [relation.left, Call.new(:neg, [relation.right])])
      end

      # Równania są równoważne, gdy ich strony różnią się stałym czynnikiem.
      def proportional?(one, two)
        ratios = samples(one, two).filter_map { |left, right| left / right unless right.zero? }
        ratios.length > 1 && !ratios.first.zero? && ratios.all? { |ratio| close?(ratio, ratios.first) }
      end

      def sets?(gold, answer)
        gold, answer = [gold, answer].map { |node| set?(node) ? node : Group.new(:set, [node]) }
        return same_interval?(gold, answer) if gold.is_a?(Interval) && answer.is_a?(Interval)
        return true if same_regions?(Regions.of_set(gold), Regions.of_set(answer))

        gold, answer = [gold, answer].map { |node| pair(node) }
        gold.is_a?(Group) && answer.is_a?(Group) && same_items?(gold, answer)
      end

      # (1,2) to także para liczb.
      def pair(node)
        open = node.is_a?(Interval) && node.low_open && node.high_open
        open ? Group.new(:tuple, [node.low, node.high]) : node
      end

      def same_interval?(gold, answer)
        return true if same_regions?(Regions.of_set(gold), Regions.of_set(answer))

        gold.low_open == answer.low_open && gold.high_open == answer.high_open &&
          equal?(gold.low, answer.low) && equal?(gold.high, answer.high)
      end

      def same_regions?(gold, answer)
        return false unless gold && answer && gold.length == answer.length

        gold.zip(answer).all? do |one, two|
          one[2..] == two[2..] && close?(one[0], two[0]) && close?(one[1], two[1])
        end
      end

      # Kolejność elementów liczy się, gdy gold jest krotką.
      def same_items?(gold, answer)
        return in_order?(gold.items, answer.items) if gold.kind == :tuple

        items = [gold, answer].map { |group| distinct(group) }
        rest = items.last.dup
        items.first.length == rest.length && items.first.all? do |item|
          index = rest.index { |other| equal?(item, other) }
          index && rest.delete_at(index)
        end
      end

      def in_order?(gold, answer)
        gold.length == answer.length && gold.zip(answer).all? { |one, two| equal?(one, two) }
      end

      def distinct(group)
        group.items.each_with_object([]) { |item, found| found << item if found.none? { |other| equal?(item, other) } }
      end

      def symbols?(gold, answer)
        names = [gold, answer].map { |node| spelled(node) }
        names.all? && names.first == names.last
      end

      # Nazwa zmiennej albo złączone nazwy czynników: ab i \text{ab} są równe.
      def spelled(node)
        case node
        when Sym then node.name
        when Const then 'e' if node.name == :e
        when Call then node.args.map { |arg| spelled(arg) || (return nil) }.join if node.name == :mul
        end
      end

      def matrices?(gold, answer)
        return false unless gold.is_a?(Matrix) && answer.is_a?(Matrix)
        return false if gold.rows.map(&:length) != answer.rows.map(&:length)

        in_order?(gold.rows.flatten(1), answer.rows.flatten(1))
      end

      def numbers?(gold, answer)
        nodes = [gold, answer].map { |node| folded(node) }
        return nodes.first == nodes.last if nodes.all? { |node| node.is_a?(Num) && node.integer? }

        values = samples(gold, answer)
        return false if values.empty?
        return rounded?(*values.first) if nodes.any? { |node| node.is_a?(Num) && node.float }

        values.all? { |left, right| close?(left, right) }
      end

      # Procent bez znaku % i iloraz liczb całkowitych jako jedna liczba.
      def folded(node)
        return node unless node.is_a?(Call)
        return node.args.first if node.name == :percent
        return node unless %i[fraction div].include?(node.name)
        return node unless node.args.all? { |arg| arg.is_a?(Num) && arg.integer? }

        value = Evaluator.call(node)
        value ? Num.new(value, false) : node
      end

      # Liczby całkowite muszą być równe dokładnie, pozostałe po zaokrągleniu.
      def rounded?(left, right)
        return false unless [left, right].all? { |value| value.real? && value.finite? }
        return close?(left, right) if [left, right].any? { |value| value.to_r.denominator == 1 }

        left.round(DIGITS).to_f == right.round(DIGITS).to_f # rubocop:disable Lint/FloatComparison
      end

      def close?(left, right)
        return left == right if left.is_a?(Rational) && right.is_a?(Rational)
        return true if left == right
        return false if [left, right].any? { |value| value.is_a?(Float) && value.infinite? }

        (left - right).abs <= TOLERANCE * [1.0, left.abs, right.abs].max
      end

      # Pary wartości obu wyrażeń. Bez zmiennych jest jedna, ze zmiennymi po jednej na punkt, w którym obie istnieją.
      def samples(gold, answer)
        names = (Evaluator.variables(gold) + Evaluator.variables(answer)).uniq.sort
        random = Random.new(names.length)
        points = Array.new(names.empty? ? 1 : POINTS) { names.to_h { |name| [name, random.rand(-4.0..4.0)] } }
        points.filter_map do |point|
          values = [gold, answer].map { |node| Evaluator.call(node, point) }
          values if values.all?
        end
      end
      private_class_method(*(singleton_methods(false) - %i[equal?]))
    end
  end
end
