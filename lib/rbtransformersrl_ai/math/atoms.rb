# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    class Parser
      # Najmniejsze części wyrażenia: liczby, zmienne i funkcje.
      module Atoms
        GREEK = %w[alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi
                   omicron rho sigma tau upsilon phi varphi chi psi omega ell angle triangle varnothing].freeze
        FUNCTIONS = %w[sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh ln log exp].freeze
        INVERSE = { 'sin' => 'arcsin', 'cos' => 'arccos', 'tan' => 'arctan' }.freeze
        LISTS = %w[max min gcd lcm].freeze
        BRACKETS = { '\\lfloor' => ['\\rfloor', :floor], '\\lceil' => ['\\rceil', :ceil], '\\lvert' =>
                     ['\\rvert', :abs], '\\vert' => ['\\vert', :abs] }.freeze
        SPECIAL = %w[\\frac \\sqrt \\binom \\pi \\infty \\emptyset \\mathbb \\begin \\overline].freeze
        STARTS = ((GREEK + GREEK.map(&:capitalize) + FUNCTIONS + LISTS).map { |name| "\\#{name}" } + BRACKETS.keys -
                  ['\\vert'] + SPECIAL).freeze
        private_constant :GREEK, :FUNCTIONS, :INVERSE, :LISTS, :BRACKETS, :SPECIAL, :STARTS

        def self.start?(command)
          STARTS.include?(command)
        end

        private

        def atom
          case kind
          when :number then number
          when :letter then letter
          when :word then word
          when :command then command
          when :operator then bracket
          else raise ParseError, 'Unexpected end'
          end
        end

        def word
          text = advance
          text.match?(/\A\d+(?:\.\d+)?\z/) ? Num.new(text.to_r, text.include?('.')) : Sym.new(text)
        end

        def number
          text = advance
          subscript
          Num.new(text.to_r, text.include?('.'))
        end

        # Wielkość liter nie ma znaczenia, a e to podstawa logarytmu naturalnego.
        def letter
          name = advance
          return Const.new(:e) if name == 'e' && value != '_'

          Sym.new("#{name.downcase}#{subscript}")
        end

        # Tekst indeksu dolnego, np. "_12", albo pusty.
        def subscript
          return '' unless accept('_')
          return "_#{advance.downcase}" unless value == '{'

          start = @position
          braces
          "_#{@tokens[(start + 1)...(@position - 1)].map(&:last).join.downcase}"
        end

        def bracket
          case advance
          when '(' then parentheses('(')
          when '[' then parentheses('[')
          when '{' then nested { sum_or_list }.tap { expect('}') }
          when '\\{' then set
          when '|' then absolute
          else raise ParseError, "Unexpected #{@tokens[@position - 1][1].inspect}"
          end
        end

        def command
          name = advance
          return Sym.new("#{name.delete_prefix('\\').downcase}#{subscript}") if greek?(name)
          return bracketed(*BRACKETS[name]) if BRACKETS.key?(name)

          function(name.delete_prefix('\\')) || special(name)
        end

        def greek?(name)
          GREEK.include?(name.delete_prefix('\\')) || GREEK.include?(name.delete_prefix('\\').downcase)
        end

        def bracketed(closing, name)
          Call.new(name, [nested { sum }]).tap { expect(closing) }
        end

        def function(name)
          return logarithm if name == 'log'
          return Call.new(name.to_sym, nested { arguments_list }) if LISTS.include?(name)

          applied(name) if FUNCTIONS.include?(name)
        end

        def arguments_list
          closing = { '(' => ')', '\\{' => '\\}', '{' => '}' }.fetch(advance) { raise ParseError, 'Expected arguments' }
          list { sum }.tap { expect(closing) }
        end

        # \sin^2 x to (\sin x)^2, a \sin^{-1} x to arcus sinus.
        def applied(name)
          degree = exponent if accept('^')
          if INVERSE.key?(name) && degree == Num.new(-1r, false)
            name = INVERSE[name]
            degree = nil
          end
          call = Call.new(name.to_sym, [argument])
          degree ? Call.new(:pow, [call, degree]) : call
        end

        def logarithm
          base = accept('_') ? atom : Num.new(10r, false)
          degree = exponent if accept('^')
          call = Call.new(:log, [argument, base])
          degree ? Call.new(:pow, [call, degree]) : call
        end

        # Argument bez nawiasów sięga do następnego działania albo następnej funkcji.
        def argument
          return power if ['(', '{'].include?(value)

          factors = [signed { power }]
          factors << power while factor? && !function_ahead? && value != '('
          factors.reduce { |left, right| Call.new(:mul, [left, right]) }
        end

        def function_ahead?
          kind == :command && FUNCTIONS.include?(value.delete_prefix('\\'))
        end

        def special(name)
          case name
          when '\\frac' then Call.new(:fraction, [group, group])
          when '\\binom' then Call.new(:binom, [group, group])
          when '\\sqrt' then root
          when '\\pi' then Const.new(:pi)
          when '\\infty' then Const.new(:infinity)
          when '\\emptyset' then Group.new(:set, [])
          when '\\mathbb' then domain
          when '\\begin' then matrix
          else raise ParseError, "Unknown command #{name}"
          end
        end

        def group
          value == '{' ? braces : raise(ParseError, 'Expected {')
        end

        def root
          degree = nested { sum }.tap { expect(']') } if accept('[')
          Call.new(:root, [group, degree || Num.new(2r, false)])
        end

        def domain
          name = group
          return Sym.new("domain_#{name.name}") if name.is_a?(Sym) && name.name != 'r'

          Interval.new(Call.new(:neg, [Const.new(:infinity)]), Const.new(:infinity), true, true)
        end
      end
    end
  end
end
