# frozen_string_literal: true

require 'csv'
require 'json'
require_relative 'dataset_files'

module RbTransformersRLAI
  # Niezmienna tabela przykładów. Każdy wiersz jest Hashem z kluczami Symbol, także w wiadomościach.
  #
  #   Dataset.new([{ 'text' => 'Ala ma kota' }])[0] # => { text: 'Ala ma kota' }
  class Dataset
    include Enumerable
    extend DatasetFiles

    # Zwraca argument, jeśli jest zbiorem, albo tworzy zbiór z tablicy.
    def self.wrap(rows)
      rows.nil? || rows.is_a?(Dataset) ? rows : new(rows)
    end

    # Zamienia klucze Hashy na symbole na każdym poziomie.
    def self.symbolize(value)
      case value
      when Hash then value.to_h { |key, item| [key.to_sym, symbolize(item)] }
      when Array then value.first.is_a?(Integer) ? value : value.map { |item| symbolize(item) }
      else value
      end
    end

    def initialize(rows)
      @rows = rows.map { |row| self.class.symbolize(row) }.freeze
    end

    def each(&block)
      return enum_for(:each) { size } unless block

      @rows.each(&block)
      self
    end

    def [](index)
      @rows.fetch(index)
    end

    def size
      @rows.size
    end
    alias length size

    def empty?
      @rows.empty?
    end

    # Nazwy kolumn pierwszego wiersza.
    def column_names
      empty? ? [] : @rows.first.keys
    end

    def column?(name)
      column_names.include?(name)
    end

    # Nowy zbiór z wierszami zwróconymi przez blok.
    def transform(&)
      self.class.new(@rows.map(&))
    end

    # Nowy zbiór z wierszami, dla których blok zwraca prawdę.
    def filter_rows(&)
      self.class.new(@rows.select(&))
    end

    # Nowy zbiór tylko z podanymi kolumnami.
    def select_columns(*names)
      transform { |row| row.slice(*names) }
    end

    # Powtarzalna losowa kolejność wierszy.
    def shuffle(seed:)
      self.class.new(@rows.shuffle(random: Random.new(seed)))
    end

    # Hash train i test z losowo wybranymi wierszami. test_size: udział zbioru testowego albo liczba wierszy.
    def train_test_split(test_size:, seed: 42)
      count = test_size.is_a?(Integer) ? test_size : (size * test_size).ceil
      raise ConfigurationError, "test_size #{test_size} leaves no rows to train or test" unless count.between?(1,
                                                                                                               size - 1)

      rows = @rows.shuffle(random: Random.new(seed))
      { train: self.class.new(rows.drop(count)), test: self.class.new(rows.first(count)) }
    end
  end
end
