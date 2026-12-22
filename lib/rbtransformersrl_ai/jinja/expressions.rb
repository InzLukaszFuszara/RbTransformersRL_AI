# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Obliczanie wyrażeń dla Evaluator.
    module Expressions
      private

      def visit_constant(value)
        value
      end

      def visit_name(name)
        @scope.fetch(name)
      end

      def visit_list(items)
        items.map { |item| visit(item) }
      end

      def visit_dict(pairs)
        pairs.to_h { |key, value| [visit(key), visit(value)] }
      end

      def visit_condition(condition, value, other)
        visit(true?(condition) ? value : other)
      end

      def visit_or(left, right)
        value = visit(left)
        Python.truthy?(value) ? value : visit(right)
      end

      def visit_and(left, right)
        value = visit(left)
        Python.truthy?(value) ? visit(right) : value
      end

      def visit_not(value) # rubocop:disable Naming/PredicateMethod
        !true?(value)
      end

      # Porównania można łączyć: a < b < c.
      def visit_compare(first, pairs)
        left = visit(first)
        pairs.all? do |operator, expression|
          right = visit(expression)
          Operators.compare(operator, left, right).tap { left = right }
        end
      end

      def visit_binary(operator, left, right)
        Operators.binary(operator, visit(left), visit(right))
      end

      def visit_negative(value)
        Operators.binary('-', 0, visit(value))
      end

      def visit_attribute(object, name)
        Operators.attribute(visit(object), name)
      end

      def visit_item(object, key)
        Operators.item(visit(object), visit(key))
      end

      def visit_slice(object, first, last, step = nil)
        Operators.slice(visit(object), *[first, last, step].map { |bound| bound && visit(bound) })
      end

      def visit_call(callable, arguments, options)
        function = visit(callable)
        raise TemplateError, "#{Operators.describe(function)} is not callable" unless function.is_a?(Callable)

        function.call(positional(arguments), named(options))
      end

      def visit_filter(value, name, arguments, options)
        Filters.call(name, visit(value), positional(arguments), named(options))
      end

      def visit_test(value, name, arguments)
        Tests.call(name, visit(value), visit_list(arguments))
      end

      def positional(arguments)
        arguments.flat_map { |argument| argument.first == :splat ? visit(argument.last) : [visit(argument)] }
      end

      def named(options)
        options.reduce({}) do |values, (name, value)|
          values.merge(name ? { name => visit(value) } : visit(value))
        end
      end

      def true?(expression)
        Python.truthy?(visit(expression))
      end
    end
  end
end
