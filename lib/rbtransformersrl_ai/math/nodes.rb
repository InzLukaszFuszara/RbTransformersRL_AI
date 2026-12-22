# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Błąd składni wyrażenia.
    class ParseError < StandardError; end

    # Liczba wymierna. float: czy zapisano ją z kropką dziesiętną?
    Num = Data.define(:value, :float) do
      def integer?
        !float && value.denominator == 1
      end
    end
    # Zmienna albo słowo.
    Sym = Data.define(:name)
    # :pi, :e, :infinity.
    Const = Data.define(:name)
    # Działanie albo funkcja, np. Call.new(:add, [a, b]).
    Call = Data.define(:name, :args)
    # kind: :set albo :tuple.
    Group = Data.define(:kind, :items)
    Interval = Data.define(:low, :high, :low_open, :high_open)
    # name: :union, :intersection, :difference.
    SetOperation = Data.define(:name, :left, :right)
    Matrix = Data.define(:rows)
    # name: :eq, :ne, :lt, :le, :gt, :ge.
    Relation = Data.define(:name, :left, :right)
    # Ciąg relacji, np. 1 < x < 3.
    Chain = Data.define(:relations)

    # Typy traktowane jako zbiory.
    SETS = [Group, Interval, SetOperation].freeze
    private_constant :SETS
  end
end
