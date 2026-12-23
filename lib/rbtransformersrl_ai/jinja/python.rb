# frozen_string_literal: true

require 'json'

module RbTransformersRLAI
  module Jinja
    # Zapis wartości tak, jak robi to Python.
    module Python
      ESCAPES = { "\n" => '\n', "\r" => '\r', "\t" => '\t', '\\' => '\\\\' }.freeze

      module_function

      # str(value)
      def str(value)
        case value
        when String then value
        when Undefined then ''
        else repr(value)
        end
      end

      # repr(value)
      def repr(value)
        case value
        when nil then 'None'
        when true then 'True'
        when false then 'False'
        when String then quote(value)
        when Array then "[#{value.map { |item| repr(item) }.join(', ')}]"
        when Hash then "{#{value.map { |key, item| "#{repr(key)}: #{repr(item)}" }.join(', ')}}"
        else number(value)
        end
      end

      # bool(value)
      def truthy?(value)
        case value
        when nil, false, Undefined, 0, 0.0 then false
        when String, Array, Hash then !value.empty?
        else true
        end
      end

      # json.dumps(value, ensure_ascii=False)
      def json(value, indent: nil, separators: nil, sort_keys: false, depth: 0)
        options = { indent: indent, separators: separators, sort_keys: sort_keys, depth: depth + 1 }
        case value
        when Hash
          value = value.sort.to_h if sort_keys
          colon = separators ? separators[1] : ': '
          wrap('{}', value.map { |key, item| "#{json_key(key)}#{colon}#{json(item, **options)}" }, options)
        when Array then wrap('[]', value.map { |item| json(item, **options) }, options)
        else json_scalar(value)
        end
      end

      def json_scalar(value)
        case value
        when nil, true, false, String then JSON.generate(value)
        when Numeric then number(value)
        else raise TemplateError, "#{value.class.name.split('::').last} is not JSON serializable"
        end
      end

      def json_key(key)
        JSON.generate(key.is_a?(String) ? key : json_scalar(key))
      end

      def wrap(brackets, items, options)
        return brackets if items.empty?

        indent, separators, depth = options.values_at(:indent, :separators, :depth)
        comma = separators ? separators[0] : ', '
        return "#{brackets[0]}#{items.join(comma)}#{brackets[1]}" unless indent

        comma = comma.rstrip unless separators
        unit = indent.is_a?(String) ? indent : ' ' * indent
        margin = "\n#{unit * depth}"
        "#{brackets[0]}#{margin}#{items.join("#{comma}#{margin}")}\n#{unit * (depth - 1)}#{brackets[1]}"
      end

      def number(value)
        case value
        when Integer then value.to_s
        when Float then float(value)
        else "<#{value.class.name.split('::').last}>"
        end
      end

      def float(value)
        return value.to_s.sub('.0e', 'e') if value.finite?
        return 'nan' if value.nan?

        value.positive? ? 'inf' : '-inf'
      end

      def quote(text)
        mark = text.include?("'") && !text.include?('"') ? '"' : "'"
        body = text.gsub(/[\n\r\t\\]/, ESCAPES)
        body = body.gsub("'") { "\\'" } if mark == "'"
        body = body.gsub(/[\x00-\x1f\x7f]/) { |char| format('\\x%02x', char.ord) }
        "#{mark}#{body}#{mark}"
      end
      private_class_method :json_scalar, :json_key, :wrap, :number, :float, :quote
    end
  end
end
