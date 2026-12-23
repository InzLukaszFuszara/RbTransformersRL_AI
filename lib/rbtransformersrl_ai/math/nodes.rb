# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Błąd składni wyrażenia.
    class ParseError < StandardError; end

    # Niezmienne wartości jak Data, którego nie ma w Ruby 3.1.
    module Node
      def self.define(*names, &block)
        Struct.new(*names) do
          include Node

          undef_method :to_a, :each
          class_eval(&block) if block
        end
      end

      def initialize(...)
        super
        freeze
      end

      def with(**changes) = self.class.new(*to_h.merge(changes).values)
    end
    private_constant :Node

    # Liczba wymierna. float: czy zapisano ją z kropką dziesiętną?
    Num = Node.define(:value, :float) do
      def integer?
        !float && value.denominator == 1
      end
    end
    # Zmienna albo słowo.
    Sym = Node.define(:name)
    # :pi, :e, :infinity.
    Const = Node.define(:name)
    # Działanie albo funkcja, np. Call.new(:add, [a, b]).
    Call = Node.define(:name, :args)
    # kind: :set albo :tuple.
    Group = Node.define(:kind, :items)
    Interval = Node.define(:low, :high, :low_open, :high_open)
    # name: :union, :intersection, :difference.
    SetOperation = Node.define(:name, :left, :right)
    Matrix = Node.define(:rows)
    # name: :eq, :ne, :lt, :le, :gt, :ge.
    Relation = Node.define(:name, :left, :right)
    # Ciąg relacji, np. 1 < x < 3.
    Chain = Node.define(:relations)

    # Typy traktowane jako zbiory.
    SETS = [Group, Interval, SetOperation].freeze
    private_constant :SETS
  end
end
