# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Metody typów Pythona dostępne w szablonach: nazwa => wywołanie z obiektem i argumentami.
    module Methods
      module_function

      # str.split i str.rsplit; bez separatora dzieli na odstępach i pomija puste części.
      def split(text, separator = nil, maxsplit = -1, right: false)
        return split_right(text, separator, maxsplit) if right && maxsplit >= 0
        return text.split(separator, maxsplit.negative? ? -1 : maxsplit + 1).then { fill(_1) } if separator
        return text.split if maxsplit.negative?

        text.lstrip.split(/\s+/, maxsplit + 1).reject(&:empty?)
      end

      # str.strip, lstrip i rstrip. chars: usuwane znaki, domyślnie odstępy.
      def strip(text, chars = nil, left: true, right: true)
        kept = chars ? ->(char) { !chars.include?(char) } : ->(char) { !char.match?(/[[:space:]]/) }
        characters = text.chars
        first = characters.index(&kept)
        return '' unless first

        text[(left ? first : 0)..(right ? characters.rindex(&kept) : -1)]
      end

      # str.replace
      def replace(text, old, new, count = -1)
        return text.gsub(old) { new } if count.negative?

        count.times.reduce([+'', text]) do |(done, rest), _|
          before, found, after = rest.partition(old)
          break [done, rest] if found.empty?

          [done << before << new, after]
        end.join
      end

      # str.startswith i str.endswith; affix może być listą.
      def affix?(text, affix, side)
        Array(affix).any? { |part| side == :start ? text.start_with?(part) : text.end_with?(part) }
      end

      def title(text)
        text.gsub(/[[:alpha:]]+/, &:capitalize)
      end

      def split_right(text, separator, maxsplit)
        parts = split(text, separator)
        return parts if parts.length <= maxsplit + 1
        return [parts[0...(parts.length - maxsplit)].join(separator), *parts.last(maxsplit)] if separator

        rest = maxsplit.times.reduce(text.rstrip) { |head, _| head.sub(/\s+\S+\z/, '') }
        [rest, *parts.last(maxsplit)]
      end

      # Ruby zwraca pustą tablicę dla pustego tekstu.
      def fill(parts)
        parts.empty? ? [''] : parts
      end

      def position(found)
        found || raise(TemplateError, 'substring or item not found')
      end
      private_class_method :split_right, :fill, :position

      STRING = {
        'split' => ->(text, sep = nil, maxsplit = -1) { split(text, sep, maxsplit) },
        'rsplit' => ->(text, sep = nil, maxsplit = -1) { split(text, sep, maxsplit, right: true) },
        'splitlines' => ->(text) { text.lines(chomp: true) },
        'strip' => ->(text, chars = nil) { strip(text, chars) },
        'lstrip' => ->(text, chars = nil) { strip(text, chars, right: false) },
        'rstrip' => ->(text, chars = nil) { strip(text, chars, left: false) },
        'startswith' => ->(text, affix) { affix?(text, affix, :start) },
        'endswith' => ->(text, affix) { affix?(text, affix, :end) },
        'removeprefix' => ->(text, affix) { text.delete_prefix(affix) },
        'removesuffix' => ->(text, affix) { text.delete_suffix(affix) },
        'replace' => ->(text, old, new, count = -1) { replace(text, old, new, count) },
        'join' => ->(text, items) { Operators.each_item(items).join(text) },
        'upper' => lambda(&:upcase), 'lower' => lambda(&:downcase),
        'capitalize' => lambda(&:capitalize), 'title' => ->(text) { title(text) },
        'count' => ->(text, part) { text.scan(part).length },
        'find' => ->(text, part) { text.index(part) || -1 }, 'rfind' => ->(text, part) { text.rindex(part) || -1 },
        'index' => ->(text, part) { position(text.index(part)) },
        'partition' => ->(text, sep) { text.partition(sep) },
        'rpartition' => ->(text, sep) { text.rpartition(sep) },
        **{ 'isdigit' => 'digit', 'isalpha' => 'alpha', 'isalnum' => 'alnum', 'isspace' => 'space' }
               .transform_values { |type| ->(text) { text.match?(/\A[[:#{type}:]]+\z/) } }
      }.freeze

      LIST = {
        'index' => ->(list, item) { position(list.index(item)) }, 'count' => ->(list, item) { list.count(item) },
        'copy' => lambda(&:dup)
      }.freeze

      DICT = {
        'items' => lambda(&:to_a), 'keys' => lambda(&:keys), 'values' => lambda(&:values),
        'get' => ->(dict, key, default = nil) { dict.fetch(key, default) }, 'copy' => lambda(&:dup)
      }.freeze
    end
  end
end
