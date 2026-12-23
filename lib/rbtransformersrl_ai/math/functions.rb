# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Działania na liczbach. Zwracają nil, gdy wynik nie istnieje albo jest zbyt duży.
    module Functions
      # Największa liczba bitów dokładnej potęgi.
      MAX_BITS = 100_000
      REAL = %i[sin cos tan sinh cosh tanh].freeze
      INVERSE = { arcsin: :asin, arccos: :acos, arctan: :atan }.freeze
      RECIPROCAL = { cot: :tan, sec: :cos, csc: :sin }.freeze
      private_constant :MAX_BITS, :REAL, :INVERSE, :RECIPROCAL

      module_function

      def call(name, args)
        return ::Math.public_send(name, args.first) if REAL.include?(name)
        return inverse(INVERSE[name], args.first) if INVERSE.key?(name)
        return div(1r, call(RECIPROCAL[name], args)) if RECIPROCAL.key?(name)

        public_send(name, *args)
      end

      def add(left, right) = left + right
      def mul(left, right) = left * right
      def neg(operand) = -operand
      def percent(operand) = operand / 100
      def exp(operand) = pow(::Math::E, operand)
      def ln(operand) = log(operand, ::Math::E)
      def abs(operand) = operand.abs
      def floor(operand) = operand.floor.to_r
      def ceil(operand) = operand.ceil.to_r
      def max(*operands) = operands.max
      def min(*operands) = operands.min

      def div(left, right)
        left / right unless right.zero?
      end
      alias fraction div
      module_function :fraction

      def mod(left, right)
        left % right unless right.zero?
      end

      def gcd(*operands)
        operands.map(&:to_i).reduce(:gcd).to_r if integers?(operands)
      end

      def lcm(*operands)
        operands.map(&:to_i).reduce(:lcm).to_r if integers?(operands)
      end

      def root(operand, degree)
        exponent = div(1r, degree)
        exponent && pow(operand, exponent)
      end

      def pow(base, exponent)
        return if (base.zero? && !exponent.real?) || (base.zero? && exponent.negative?)
        return exact_power(base, exponent.to_i) if base.is_a?(Rational) && integers?([exponent])

        base = Complex(base, 0) if base.real? && base.negative? && !integers?([exponent])
        base**exponent
      end

      def exact_power(base, exponent)
        size = [base.numerator.abs, base.denominator].max.bit_length
        base**exponent if size * exponent.abs <= MAX_BITS || size == 1
      end

      def log(operand, base)
        return if operand.zero? || base.zero?

        divisor = natural(base)
        natural(operand) / divisor unless divisor.zero?
      end

      # Logarytm liczby ujemnej ma część urojoną pi.
      def natural(operand)
        return Complex(::Math.log(operand.abs), operand.arg) unless operand.real?

        operand.negative? ? Complex(::Math.log(-operand), ::Math::PI) : ::Math.log(operand)
      end

      def factorial(operand)
        return if operand > 1000
        return (1..operand.to_i).reduce(1, :*).to_r if integers?([operand]) && !operand.negative?

        ::Math.gamma(operand + 1)
      end

      def binom(count, chosen)
        parts = [count, chosen, count - chosen].map { |operand| factorial(operand) }
        parts.first / (parts[1] * parts[2]) if parts.all?
      end

      def inverse(name, operand)
        ::Math.public_send(name, operand)
      end

      def integers?(operands)
        operands.all? { |operand| operand.is_a?(Rational) && operand.denominator == 1 }
      end
    end
  end
end
