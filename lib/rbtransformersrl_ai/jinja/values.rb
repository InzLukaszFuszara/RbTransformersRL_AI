# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Nieznana nazwa lub pole: pusty tekst, fałsz i pusta lista, ale błąd przy próbie użycia.
    class Undefined
      attr_reader :name

      def initialize(name)
        @name = name
      end

      def ==(other)
        other.is_a?(Undefined)
      end
      alias eql? ==

      def hash
        Undefined.hash
      end
    end

    # Obiekt namespace(...), którego pola można zmieniać wewnątrz pętli.
    Namespace = Struct.new(:fields)

    # Wartość, którą szablon może wywołać. block dostaje listę argumentów i Hash argumentów nazwanych.
    class Callable
      def initialize(&block)
        @block = block
      end

      def call(arguments = [], options = {})
        @block.call(arguments, options)
      end
    end

    # Zmienne bloku; odczyt sięga do bloków zewnętrznych, a zapis nie.
    class Scope
      def initialize(parent = nil, values = {})
        @parent = parent
        @values = values
      end

      def []=(name, value)
        @values[name] = value
      end

      def fetch(name)
        @values.fetch(name) { @parent ? @parent.fetch(name) : Undefined.new(name) }
      end
    end
  end
end
