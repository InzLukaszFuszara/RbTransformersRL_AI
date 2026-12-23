# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Funkcje i zmienna loop dostępne w każdym szablonie.
    module Globals
      MAX_RANGE = 100_000

      FUNCTIONS = {
        'range' => Callable.new { |arguments, _| range(*arguments) },
        'namespace' => Callable.new { |arguments, options| Namespace.new({}.merge(*arguments, options)) },
        'dict' => Callable.new { |arguments, options| {}.merge(*arguments.map(&:to_h), options) },
        'raise_exception' => Callable.new { |arguments, _| raise TemplateError, arguments.first.to_s },
        'strftime_now' => Callable.new { |arguments, _| Time.now.strftime(arguments.first) }
      }.freeze

      module_function

      def range(first, last = nil, step = 1, limit: MAX_RANGE)
        first, last = 0, first unless last # rubocop:disable Style/ParallelAssignment
        raise TemplateError, 'step cannot be zero' if step.zero?

        length = [(last - first).fdiv(step).ceil, 0].max
        raise TemplateError, "range is limited to #{MAX_RANGE} items" if limit && length > limit

        Array.new(length) { |index| first + (index * step) }
      end

      # Zmienna loop dla elementu o numerze index.
      def loop_state(items, index)
        count = items.length
        {
          'index' => index + 1, 'index0' => index, 'revindex' => count - index, 'revindex0' => count - index - 1,
          'first' => index.zero?, 'last' => index == count - 1, 'length' => count,
          'previtem' => index.zero? ? Undefined.new('previtem') : items[index - 1],
          'nextitem' => index == count - 1 ? Undefined.new('nextitem') : items[index + 1],
          'cycle' => Callable.new { |arguments, _| arguments[index % arguments.length] }
        }
      end
    end
  end
end
