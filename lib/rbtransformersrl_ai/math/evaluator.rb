# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Wartość wyrażenia: Rational, dopóki wynik jest dokładny, w przeciwnym razie Float albo Complex.
    module Evaluator
      CONSTANTS = { pi: ::Math::PI, e: ::Math::E, infinity: Float::INFINITY }.freeze
      private_constant :CONSTANTS

      module_function

      # variables: Hash nazwa => liczba. nil, gdy wartości nie da się policzyć.
      def call(node, variables = {})
        case node
        when Num then node.value
        when Const then CONSTANTS.fetch(node.name)
        when Sym then variables[node.name]
        when Call then apply(node, variables)
        end
      end

      # Liczba rzeczywista albo nieskończoność, nil dla wyrażeń ze zmiennymi.
      def real(node)
        value = call(node)
        value if value.is_a?(Rational) || (value.is_a?(Float) && !value.nan?)
      end

      def apply(node, variables)
        args = node.args.map { |arg| call(arg, variables) || (return nil) }
        value = Functions.call(node.name, args)
        value if value && (finite?(value) || (infinite?(value) && args.any? { |arg| infinite?(arg) }))
      rescue ::Math::DomainError, ZeroDivisionError, RangeError, TypeError, NoMethodError
        nil
      end

      def infinite?(value)
        value.is_a?(Float) && value.infinite?
      end

      def finite?(value)
        value.is_a?(Rational) || value.finite?
      end
      private_class_method :apply, :infinite?, :finite?

      # Nazwy zmiennych w wyrażeniu.
      def variables(node)
        case node
        when Sym then [node.name]
        when Call then node.args.flat_map { |arg| variables(arg) }.uniq
        else []
        end
      end
    end
  end
end
