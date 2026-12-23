# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Testy: wartosc is nazwa(argument).
    module Tests
      COMPARISONS = { 'equalto' => '==', 'eq' => '==', '==' => '==', 'ne' => '!=', '!=' => '!=', 'gt' => '>',
                      'greaterthan' => '>', '>' => '>', 'ge' => '>=', '>=' => '>=', 'lt' => '<', 'lessthan' => '<',
                      '<' => '<', 'le' => '<=', '<=' => '<=', 'in' => 'in' }.freeze

      TESTS = {
        'defined' => ->(value) { !value.is_a?(Undefined) }, 'undefined' => ->(value) { value.is_a?(Undefined) },
        'none' => lambda(&:nil?), 'true' => ->(value) { value == true }, 'false' => ->(value) { value == false },
        'boolean' => ->(value) { [true, false].include?(value) }, 'string' => ->(value) { value.is_a?(String) },
        'mapping' => ->(value) { value.is_a?(Hash) }, 'integer' => ->(value) { value.is_a?(Integer) },
        'float' => ->(value) { value.is_a?(Float) },
        'number' => ->(value) { value.is_a?(Numeric) || [true, false].include?(value) },
        'iterable' => ->(value) { [String, Array, Hash, Undefined].any? { |type| value.is_a?(type) } },
        'sequence' => ->(value) { [String, Array, Hash, Undefined].any? { |type| value.is_a?(type) } },
        'callable' => ->(value) { value.is_a?(Callable) },
        'sameas' => ->(value, other) { value.equal?(other) },
        'odd' => lambda(&:odd?), 'even' => lambda(&:even?),
        'divisibleby' => ->(value, other) { (value % other).zero? },
        'lower' => ->(value) { value == value.downcase }, 'upper' => ->(value) { value == value.upcase }
      }.freeze

      module_function

      def call(name, value, arguments)
        return Operators.compare(COMPARISONS[name], value, arguments.fetch(0)) if COMPARISONS.key?(name)

        test = TESTS.fetch(name) { raise TemplateError, "Unknown test #{name}" }
        test.call(value, *arguments)
      end
    end
  end
end
