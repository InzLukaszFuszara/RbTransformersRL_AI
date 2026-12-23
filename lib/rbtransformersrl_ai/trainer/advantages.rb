# frozen_string_literal: true

module RbTransformersRLAI
  # Zamienia nagrody na przewagi względem innych odpowiedzi na ten sam prompt. nil oznacza brak nagrody.
  module Advantages
    # advantages: liczby dla odpowiedzi, rewards: ważone sumy nagród, zero_std: udział grup bez różnic w nagrodach.
    Result = Struct.new(:advantages, :rewards, :zero_std)

    EPSILON = 1e-4
    private_constant :EPSILON

    module_function

    # scores: dla każdej odpowiedzi tablica nagród z kolejnych funkcji. Odpowiedzi na jeden prompt, w liczbie
    # group_size, stoją obok siebie.
    def compute(scores, group_size:, weights:, aggregation: :sum_then_normalize, scale: :group)
      rewards = weighted(scores, weights)
      advantages, deviations = if aggregation == :sum_then_normalize
                                 centered(rewards, group_size, scale)
                               else
                                 standardized(weighted(normalize_columns(scores, group_size), weights), rewards.length)
                               end
      zero = deviations.count { |value| value && value.abs <= 1e-8 }
      Result.new(advantages.map { |value| value || 0.0 }, rewards, zero.fdiv(rewards.length))
    end

    # Średnia bez wartości nil albo nil.
    def mean(values)
      values = values.compact
      values.sum.fdiv(values.length) unless values.empty?
    end

    # Odchylenie standardowe z próby bez wartości nil; nil dla mniej niż dwóch wartości.
    def deviation(values)
      values = values.compact
      return if values.length < 2

      average = mean(values)
      Math.sqrt(values.sum { |value| (value - average)**2 } / (values.length - 1))
    end

    # Ważona suma nagród każdej odpowiedzi, nil bez żadnej nagrody.
    def weighted(scores, weights)
      scores.map do |row|
        products = row.zip(weights).filter_map { |score, weight| score && (score * weight) }
        products.sum unless products.empty?
      end
    end

    def centered(rewards, group_size, scale)
      overall = spread(rewards, rewards.length)
      deviations = []
      advantages = rewards.each_slice(group_size).flat_map do |group|
        divisor = scale == :batch ? overall : spread(group, group_size)
        deviations.concat([divisor] * group.length)
        average = mean(group)
        group.map { |reward| scale == :none ? reward && (reward - average) : ratio(reward, average, divisor) }
      end
      [advantages, deviations]
    end

    # Wartości sprowadzone do średniej 0 i odchylenia 1 oraz to odchylenie powtórzone count razy.
    def standardized(rewards, count)
      average = mean(rewards)
      divisor = spread(rewards, count)
      [rewards.map { |reward| ratio(reward, average, divisor) }, [divisor] * count]
    end

    # Każda funkcja nagrody jest normalizowana osobno w grupie.
    def normalize_columns(scores, group_size)
      scores.each_slice(group_size).flat_map do |group|
        group.transpose.map do |column|
          average = mean(column)
          divisor = spread(column, group_size)
          column.map { |score| ratio(score, average, divisor) }
        end.transpose
      end
    end

    # Pojedyncza odpowiedź nie ma rozrzutu.
    def spread(values, size)
      size == 1 ? 0.0 : deviation(values)
    end

    def ratio(value, average, divisor)
      (value - average) / (divisor + EPSILON) if value && divisor
    end
    private_class_method :centered, :normalize_columns, :ratio
  end
end
