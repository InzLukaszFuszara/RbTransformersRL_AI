# frozen_string_literal: true

module RbTransformersRLAI
  # Wczytywanie zbiorów z plików i z Polars. Metody klasy Dataset.
  module DatasetFiles
    READERS = { 'jsonl' => :from_jsonl, 'json' => :from_json, 'csv' => :from_csv, 'parquet' => :from_parquet }.freeze
    BOOLEANS = { 'true' => true, 'false' => false }.freeze
    # Kolumna CSV zmienia typ tylko wtedy, gdy pasują do niego wszystkie jej wartości.
    COLUMN_TYPES = {
      /\A(true|false)\z/i => ->(text) { BOOLEANS[text.downcase] },
      /\A[-+]?(0|[1-9]\d*)\z/ => :to_i.to_proc,
      /\A[-+]?\d+(\.\d+)?(e[-+]?\d+)?\z/i => :to_f.to_proc
    }.freeze
    private_constant :BOOLEANS, :COLUMN_TYPES

    # Wczytuje plik .jsonl, .json, .csv lub .parquet albo katalog, w którym pliki zbioru split nazywają się np.
    # train.jsonl lub data/train-00000-of-00002.parquet.
    def load(path, split: 'train')
      return read(path) unless File.directory?(path)

      files = Dir.glob("{,data/}#{split}{,-*}.{#{READERS.keys.join(',')}}", base: path).sort
      raise ConfigurationError, "No files of split #{split} in #{path}" if files.empty?

      concatenate(files.map { |file| read(File.join(path, file)) })
    end

    # Wczytuje plik JSON Lines.
    def from_jsonl(path)
      new(File.foreach(path, encoding: 'UTF-8').reject { |line| line.strip.empty? }.map { |line| JSON.parse(line) })
    end

    # Wczytuje tablicę obiektów JSON.
    def from_json(path)
      rows = JSON.parse(File.read(path, encoding: 'UTF-8'))
      raise ConfigurationError, "#{path} must contain a JSON array of objects" unless rows.is_a?(Array)

      new(rows)
    end

    # Wczytuje plik CSV z nagłówkiem. Rozpoznaje kolumny liczb i wartości logicznych, a puste pole to nil.
    def from_csv(path)
      table = CSV.read(path, headers: true, encoding: 'UTF-8')
      columns = table.headers.to_h { |name| [name, typed(table[name])] }
      new(Array.new(table.length) { |index| columns.transform_values { |values| values[index] } })
    end

    # Wczytuje plik Parquet. Wymaga gemu polars-df.
    def from_parquet(path)
      require 'polars-df'
      from_polars(Polars.read_parquet(path))
    rescue LoadError => e
      raise unless e.path == 'polars-df'

      raise LoadError, 'Reading Parquet files requires the polars-df gem', cause: e
    end

    # Zbiór z Polars::DataFrame lub Polars::LazyFrame. Listy i struktury stają się tablicami i Hashami.
    def from_polars(frame)
      frame = frame.collect if frame.respond_to?(:collect)
      new(frame.rows(named: true))
    end

    # Jeden zbiór z wierszami kolejnych zbiorów, które muszą mieć te same kolumny.
    def concatenate(datasets)
      columns = datasets.map { |dataset| dataset.column_names.sort }.uniq
      raise ConfigurationError, "Datasets have different columns: #{columns.map(&:inspect).join(' and ')}" \
        if columns.length > 1

      new(datasets.flat_map(&:to_a))
    end

    # Łączy zbiory opisane Hashami path, split, columns i fraction. fraction to udział w wyniku: z każdego zbioru
    # bierze początkowe wiersze, tak żeby żadnego nie zabrakło.
    def mixture(sources)
      datasets = sources.map do |source|
        dataset = load(source.fetch(:path), split: source.fetch(:split, 'train'))
        source[:columns] ? dataset.select_columns(*source[:columns].map(&:to_sym)) : dataset
      end
      fractions = sources.map { |source| source[:fraction] }
      concatenate(fractions.any? ? portions(datasets, fractions) : datasets)
    end

    private

    def read(path)
      type = File.extname(path).delete_prefix('.').downcase
      reader = READERS.fetch(type) { raise ConfigurationError, "Unsupported dataset file #{path}" }
      public_send(reader, path)
    end

    def typed(values)
      present = values.compact
      _, convert = COLUMN_TYPES.find { |pattern, _| present.any? && present.all?(pattern) }
      convert ? values.map { |value| value && convert.call(value) } : values
    end

    def portions(datasets, fractions)
      raise ConfigurationError, 'fraction must be positive and set for all datasets or for none' \
        unless fractions.all? { |fraction| fraction&.positive? }

      weights = fractions.map { |fraction| fraction.fdiv(fractions.sum) }
      total = datasets.zip(weights).map { |dataset, weight| dataset.size / weight }.min
      datasets.zip(weights).map { |dataset, weight| Dataset.new(dataset.first((weight * total).round(half: :even))) }
    end
  end
end
