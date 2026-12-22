# frozen_string_literal: true

module RbTransformersRLAI
  # Zbiera wartości między wpisami do dziennika i zwraca ich średnie.
  class Metrics
    def initialize
      @values = Hash.new { |hash, key| hash[key] = [] }
    end

    # Dodaje wartości do uśrednienia.
    def add(values)
      values.each { |name, value| @values[name] << value }
    end

    # Zapamiętuje tylko ostatnią wartość.
    def set(values)
      values.each { |name, value| @values[name] = [value] }
    end

    # Zwraca średnie z prefiksem w nazwach i czyści zebrane wartości.
    def flush(prefix: '')
      averages = @values.to_h do |name, values|
        [:"#{prefix}#{name}", values.length == 1 ? values.first : values.sum.fdiv(values.length)]
      end
      @values.clear
      averages
    end
  end
end
