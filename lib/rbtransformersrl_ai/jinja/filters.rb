# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Filtry: wartosc|nazwa(argumenty). Nazwy metod odpowiadają nazwom filtrów.
    module Filters
      ALIASES = { 'count' => 'length', 'd' => 'default', 'e' => 'escape' }.freeze
      HTML = { '&' => '&amp;', '<' => '&lt;', '>' => '&gt;', '"' => '&#34;', "'" => '&#39;' }.freeze

      module_function

      def call(name, value, arguments, options)
        name = ALIASES.fetch(name, name)
        raise TemplateError, "Unknown filter #{name}" unless NAMES.include?(name)

        send(name, value, *arguments.drop(names(name).length), **named(name, arguments),
**options.transform_keys(&:to_sym))
      end

      def length(value) = value.is_a?(String) || value.is_a?(Hash) ? value.length : Operators.each_item(value).length
      def string(value) = Python.str(value)
      def safe(value) = Python.str(value)
      def upper(value) = Python.str(value).upcase
      def lower(value) = Python.str(value).downcase
      def capitalize(value) = Python.str(value).capitalize
      def title(value) = Python.str(value).gsub(/[^\s({\[<-]+/, &:capitalize)
      def trim(value, chars: nil) = Methods.strip(Python.str(value), chars)
      def escape(value) = Python.str(value).gsub(/[&<>"']/, HTML)
      def list(value) = Operators.each_item(value).dup
      def reverse(value) = value.is_a?(String) ? value.reverse : Operators.each_item(value).reverse
      def abs(value) = value.abs
      def float(value, default: 0.0) = Float(value, exception: false) || default
      def items(value) = value.is_a?(Undefined) ? [] : value.to_a

      def int(value, default: 0)
        value.is_a?(Numeric) ? value.to_i : Integer(value.to_s.strip, 10, exception: false) || default
      end

      def first(value)
        list(value).first.then { |item| length(value).zero? ? Undefined.new('first') : item }
      end

      def last(value)
        list(value).last.then { |item| length(value).zero? ? Undefined.new('last') : item }
      end

      def default(value, default_value: '', boolean: false)
        value.is_a?(Undefined) || (boolean && !Python.truthy?(value)) ? default_value : value
      end

      def replace(value, old:, new:, count: nil)
        Methods.replace(Python.str(value), old, new, count || -1)
      end

      def join(value, d: '', attribute: nil)
        list(value).map { |item| Python.str(attribute ? field(item, attribute) : item) }.join(d)
      end

      def tojson(value, ensure_ascii: false, indent: nil, separators: nil, sort_keys: false)
        text = Python.json(value, indent: indent, separators: separators, sort_keys: sort_keys)
        ensure_ascii ? text.gsub(/[^\x00-\x7f]/) { |char| JSON.generate(char, ascii_only: true)[1...-1] } : text
      end

      def dictsort(value, case_sensitive: false, by: 'key', reverse: false)
        sorted = value.to_a.sort_by { |pair| sort_key(pair[by == 'key' ? 0 : 1], case_sensitive) }
        reverse ? sorted.reverse : sorted
      end

      def sort(value, reverse: false, case_sensitive: false, attribute: nil)
        keyed = list(value).each_with_index.map do |item, index|
          [sort_key(attribute ? field(item, attribute) : item, case_sensitive), reverse ? -index : index, item]
        end
        sorted = keyed.sort { |left, right| left.first(2) <=> right.first(2) }.map(&:last)
        reverse ? sorted.reverse : sorted
      end

      def unique(value, case_sensitive: false, attribute: nil)
        list(value).uniq { |item| sort_key(attribute ? field(item, attribute) : item, case_sensitive) }
      end

      def map(value, name = nil, *arguments, attribute: nil, default: nil)
        return list(value).map { |item| call(name, item, arguments, {}) } unless attribute

        list(value).map do |item|
          found = field(item, attribute)
          found.is_a?(Undefined) && default ? default : found
        end
      end

      def select(value, test = nil, *arguments)
        list(value).select { |item| passes?(item, test, arguments) }
      end

      def reject(value, test = nil, *arguments)
        list(value).reject { |item| passes?(item, test, arguments) }
      end

      def selectattr(value, attribute, test = nil, *arguments)
        list(value).select { |item| passes?(field(item, attribute), test, arguments) }
      end

      def rejectattr(value, attribute, test = nil, *arguments)
        list(value).reject { |item| passes?(field(item, attribute), test, arguments) }
      end

      def sum(value, attribute: nil, start: 0)
        list(value).sum(start) { |item| attribute ? field(item, attribute) : item }
      end

      def min(value) = list(value).min
      def max(value) = list(value).max

      def round(value, precision: 0, method: 'common')
        return value.to_f.round(precision, half: :even).to_f if method == 'common'

        { 'ceil' => :ceil, 'floor' => :floor }.fetch(method)
                                              .then { value.public_send(_1, precision).to_f }
      end

      def indent(value, width: 4, first: false, blank: false)
        margin = width.is_a?(String) ? width : ' ' * width
        lines = Python.str(value).split("\n", -1)
        lines = lines.each_with_index.map do |line, index|
          (index.zero? && !first) || (line.empty? && !blank && index.positive?) ? line : margin + line
        end
        lines.join("\n")
      end

      # Nazwy argumentów filtra w kolejności, w jakiej można je podać bez nazwy.
      def names(filter)
        rest = method(filter).parameters.any? { |kind, _| kind == :rest }
        rest ? [] : method(filter).parameters.filter_map { |kind, name| name if %i[key keyreq].include?(kind) }
      end

      def named(filter, arguments)
        names(filter).zip(arguments).first(arguments.length).to_h.compact
      end

      # Pole elementu; nazwa może zawierać kropki, np. 'function.name'.
      def field(item, name)
        return Operators.item(item, name) if name.is_a?(Integer)

        name.split('.').reduce(item) { |value, part| Operators.item(value, part.match?(/\A\d+\z/) ? part.to_i : part) }
      end

      def passes?(value, test, arguments)
        test ? Tests.call(test, value, arguments) : Python.truthy?(value)
      end

      def sort_key(value, case_sensitive)
        value.is_a?(String) && !case_sensitive ? value.downcase : value
      end

      NAMES = (singleton_methods(false).map(&:to_s) - %w[call names named field passes? sort_key]).freeze
      private_constant :NAMES
      private_class_method :names, :named, :field, :passes?, :sort_key
    end
  end
end
