# frozen_string_literal: true

module RbTransformersRLAI
  # Łączenie krótkich sekwencji w wiersze o długości do seq_length (pack_dataset w TRL).
  module Packing
    STRATEGIES = %i[bfd bfd_split wrapped].freeze

    # Pojemniki uporządkowane według wolnego miejsca. best_fit zwraca najstarszy z najciaśniejszych.
    class Bins
      attr_reader :all

      def initialize(capacity)
        @capacity = capacity
        @all = []
        @spaces = []
        @queues = Hash.new { |hash, key| hash[key] = [] }
      end

      # Dodaje element o podanej długości do najlepiej pasującego pojemnika.
      def add(item, length)
        index = @spaces.bsearch_index { |space| space >= length }
        bin, space = index ? take(index) : open_bin
        bin << item
        store(bin, space - length)
      end

      private

      def open_bin
        @all << []
        [@all.last, @capacity]
      end

      def take(index)
        space = @spaces[index]
        bin = @queues[space].shift
        @spaces.delete_at(index) if @queues[space].empty?
        [bin, space]
      end

      def store(bin, space)
        return if space.zero?

        position = @spaces.bsearch_index { |value| value >= space } || @spaces.length
        @spaces.insert(position, space) unless @spaces[position] == space
        @queues[space] << bin
      end
    end
    private_constant :Bins

    module_function

    # Pakuje kolumny z listami równej długości.
    #
    # * :bfd — Best Fit Decreasing, ucina sekwencje dłuższe niż seq_length;
    # * :bfd_split — jak :bfd, ale dzieli za długie sekwencje;
    # * :wrapped — skleja wszystko i tnie co seq_length tokenów.
    #
    # Strategie bfd dodają kolumnę seq_lengths. Jak w TRL wiersze są pakowane w grupach po batch_size.
    def pack_dataset(dataset, seq_length, strategy: :bfd, batch_size: 1000)
      raise ArgumentError, "Invalid packing strategy #{strategy.inspect}" unless STRATEGIES.include?(strategy)
      raise ArgumentError, 'seq_length must be positive' unless seq_length.positive?

      check_columns(dataset)
      Dataset.new(dataset.each_slice(batch_size).flat_map { |rows| pack_rows(rows, seq_length, strategy) })
    end

    def pack_rows(rows, seq_length, strategy)
      return wrap(rows, seq_length) if strategy == :wrapped

      rows = rows.flat_map { |row| slices(row, seq_length) } if strategy == :bfd_split
      rows = rows.map { |row| row.transform_values { |values| values.first(seq_length) } }
      best_fit_decreasing(rows, seq_length)
    end

    def best_fit_decreasing(rows, seq_length)
      bins = Bins.new(seq_length)
      rows = rows.reject { |row| row_length(row).zero? }
      rows.sort_by.with_index { |row, index| [-row_length(row), index] }.each { |row| bins.add(row, row_length(row)) }
      bins.all.map { |bin| concatenate(bin).merge(seq_lengths: bin.map { |row| row_length(row) }) }
    end

    def row_length(row)
      row.values.first.length
    end

    def wrap(rows, seq_length)
      slices(concatenate(rows), seq_length)
    end

    # Dzieli wszystkie kolumny wiersza na kolejne fragmenty.
    def slices(row, seq_length)
      parts = row.transform_values { |values| values.each_slice(seq_length).to_a }
      Array.new(parts.values.first.length) { |index| parts.transform_values { |values| values[index] } }
    end

    def concatenate(rows)
      rows.first.keys.to_h { |key| [key, rows.flat_map { |row| row[key] }] }
    end

    def check_columns(dataset)
      dataset.each do |row|
        raise TypeError, 'Packing requires all columns to be lists' unless row.values.all?(Array)
        raise ArgumentError, 'All columns must have the same length' if row.values.map(&:length).uniq.length > 1
      end
    end
    private_class_method :pack_rows, :best_fit_decreasing, :row_length, :wrap, :slices, :concatenate, :check_columns
  end
end
