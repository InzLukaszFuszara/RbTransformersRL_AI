# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Znajduje wynik w tekście i zamienia go na wyrażenie.
    class Extractor
      # solution: czy tekst jest rozwiązaniem wzorcowym? Wtedy wynik może stać poza \boxed{}, a po nieudanym rozbiorze
      # sprawdzane są następne wyrażenia LaTeX, ale nie zwykłe liczby, bo mogłyby pochodzić z niezrozumianego zapisu.
      # W odpowiedzi modelu liczy się tylko pierwsze miejsce.
      def initialize(solution:)
        @solution = solution
      end

      # Zwraca Parsed albo nil.
      def call(text)
        first = nil
        patterns.group_by(&:first).sort.each do |_priority, group|
          candidates(text, group).each do |match, kind|
            next if first && kind == :plain

            parsed = read(match, kind)
            return parsed if parsed.value || !@solution

            first ||= parsed unless parsed.text.empty?
          end
        end
        first
      rescue Patterns::TimeoutError
        first
      end

      private

      def patterns
        @solution ? Patterns.solution : Patterns.answer
      end

      # Dopasowania od końca tekstu; z kończących się w tym samym miejscu najpierw dłuższe. W rozwiązaniu dla każdego
      # priorytetu liczy się najwyżej jedno udane.
      def candidates(text, group)
        found = group.flat_map { |_priority, pattern, kind| matches(text, pattern).map { |match| [match, kind] } }
        found.sort_by.with_index { |(match, _), index| [-match.end(0), match.begin(0), index] }
      end

      def matches(text, pattern)
        found = []
        position = 0
        while position <= text.length && (match = Patterns.match(pattern, text, position))
          found << match
          position = [match.end(0), match.begin(0) + 1].max
        end
        found
      end

      def read(match, kind)
        kind == :plain ? plain(match) : latex(match, kind)
      end

      def plain(match)
        groups = match.named_captures.compact
        return Parsed.new(parse(groups['expr']), groups['expr']) if groups['expr']

        integer = part(groups, 'integer').delete(', ')
        decimal = part(groups, 'decimal').tr(',', '.')
        text = "#{integer.empty? ? 0 : integer}#{decimal}"
        value = Num.new(text.to_r, !decimal.empty?)
        Parsed.new(groups['percent'] ? Call.new(:percent, [value]) : value, text)
      end

      def part(groups, prefix)
        groups.find { |name, _| name.start_with?(prefix) }&.last.to_s
      end

      def latex(match, kind)
        groups = match.named_captures.compact
        parts = groups.reject { |name, _| name.end_with?('_percent') }.map do |name, content|
          text = Normalizer.call(content, repair: @solution, boxed: kind == :boxed ? :last : :all)
          value = parse(text)
          value = Call.new(:percent, [value]) if value && groups["#{name[/\A[^_]+/]}_percent"]
          Parsed.new(value, text)
        end
        parts.length > 1 && parts.all?(&:value) ? joined(parts) : parts.first
      end

      def joined(parts)
        items = parts.map(&:value).flat_map { |value| value.is_a?(Group) && value.kind == :set ? value.items : [value] }
        Parsed.new(Group.new(:set, items), parts.map(&:text).join(' and '))
      end

      def parse(text)
        Parser.parse(text)
      rescue ParseError
        nil
      end
    end
  end
end
