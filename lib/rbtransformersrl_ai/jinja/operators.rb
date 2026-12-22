# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Działania, porównania i indeksowanie według reguł Pythona. Krotki są zwykłymi listami.
    module Operators
      NUMERIC = {
        '+' => :+, '-' => :-, '*' => :*, '%' => :%, '**' => :**
      }.freeze
      # Metody, do których szablon ma dostęp przez kropkę.
      METHODS = { String => Methods::STRING, Array => Methods::LIST, Hash => Methods::DICT }.freeze

      module_function

      def binary(operator, left, right)
        return Python.str(left) + Python.str(right) if operator == '~'
        return arithmetic(operator, left, right) if left.is_a?(Numeric) && right.is_a?(Numeric)
        return left + right if operator == '+' && joinable?(left, right)
        return left * [right, 0].max if operator == '*' && left.is_a?(String) && right.is_a?(Integer)

        raise TemplateError, "unsupported operands for #{operator}: #{describe(left)} and #{describe(right)}"
      end

      def compare(operator, left, right)
        case operator
        when '==' then left == right
        when '!=' then left != right
        when 'in' then include?(right, left)
        when 'not in' then !include?(right, left)
        else ordered(operator, left, right)
        end
      end

      # Pole obiektu: najpierw metoda, potem klucz, jak getattr przed getitem.
      def attribute(object, name)
        raise TemplateError, "#{describe(object)} has no attribute #{name.inspect}" if object.is_a?(Undefined)
        return object.fields.fetch(name) { Undefined.new(name) } if object.is_a?(Namespace)

        method = METHODS[object.class]&.[](name)
        return Callable.new { |arguments, options| method.call(object, *arguments, **options) } if method

        object.is_a?(Hash) ? object.fetch(name) { Undefined.new(name) } : Undefined.new(name)
      end

      def item(object, key)
        case object
        when Hash then object.fetch(key) { key.is_a?(String) ? attribute(object, key) : Undefined.new(key.to_s) }
        when Array, String then key.is_a?(Integer) ? element(object, key) : attribute(object, key.to_s)
        else attribute(object, key.to_s)
        end
      end

      # Wycinek [first:last:step].
      def slice(object, first, last, step)
        raise TemplateError, "#{describe(object)} cannot be sliced" unless object.is_a?(Array) || object.is_a?(String)

        step ||= 1
        first = bound(first, object.length, step) || (step.positive? ? 0 : object.length - 1)
        last = bound(last, object.length, step) || (step.positive? ? object.length : -1)
        # Krok równy zero zgłasza błąd w range.
        picked = Globals.range(first, last, step, limit: nil).map { |index| object[index] }
        object.is_a?(String) ? picked.join : picked
      end

      # Elementy, po których przechodzi pętla.
      def each_item(value)
        case value
        when Array then value
        when Hash then value.keys
        when String then value.chars
        when Undefined then []
        else raise TemplateError, "#{describe(value)} is not iterable"
        end
      end

      def describe(value)
        return "undefined value #{value.name.inspect}" if value.is_a?(Undefined)

        value.nil? ? 'none' : value.class.name.split('::').last.downcase
      end

      def joinable?(left, right)
        [String, Array].any? { |type| left.is_a?(type) && right.is_a?(type) }
      end

      def arithmetic(operator, left, right)
        raise TemplateError, 'division by zero' if right.zero? && %w[/ // %].include?(operator)

        case operator
        when '/' then left.fdiv(right)
        when '//' then left.is_a?(Integer) && right.is_a?(Integer) ? left.div(right) : (left / right).floor.to_f
        else left.public_send(NUMERIC.fetch(operator), right)
        end
      end

      def ordered(operator, left, right)
        left.public_send(operator, right)
      rescue NoMethodError, ArgumentError
        raise TemplateError, "cannot compare #{describe(left)} and #{describe(right)}"
      end

      def include?(container, value)
        case container
        when String
          raise TemplateError, "#{describe(value)} in string is not supported" unless value.is_a?(String)

          container.include?(value)
        when Hash then container.key?(value)
        else each_item(container).include?(value)
        end
      end

      def element(object, index)
        object[index] || (index < object.length && index >= -object.length ? nil : Undefined.new(index.to_s))
      end

      def bound(index, length, step)
        return unless index

        index += length if index.negative?
        step.positive? ? index.clamp(0, length) : index.clamp(-1, length - 1)
      end
      private_class_method :joinable?, :arithmetic, :ordered, :include?, :element, :bound
    end
  end
end
