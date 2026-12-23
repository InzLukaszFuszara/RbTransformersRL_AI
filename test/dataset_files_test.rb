# frozen_string_literal: true

require_relative 'test_helper'
require 'polars-df'

class DatasetFilesTest < Minitest::Test
  include TestSupport

  ROWS = [{ prompt: 'ala', completion: ' ma "kota",', label: true },
          { prompt: 'pies', completion: "a\nb", label: false }].freeze

  def in_directory(files)
    Dir.mktmpdir do |directory|
      files.each do |name, content|
        path = File.join(directory, name)
        FileUtils.mkdir_p(File.dirname(path))
        File.write(path, content)
      end
      yield directory
    end
  end

  def jsonl(rows) = rows.map { |row| "#{JSON.generate(row)}\n" }.join
  def numbers(range) = jsonl(range.map { |number| { text: number.to_s } })
  def texts(dataset) = dataset.map { |row| row[:text].to_i }

  def test_every_file_type_gives_the_same_rows
    csv = CSV.generate { |file| [ROWS.first.keys, *ROWS.map(&:values)].each { |row| file << row } }
    in_directory('a.jsonl' => jsonl(ROWS), 'a.json' => JSON.generate(ROWS), 'a.csv' => csv) do |directory|
      Polars::DataFrame.new(ROWS).write_parquet(File.join(directory, 'a.parquet'))
      %w[jsonl json csv parquet].each do |type|
        assert_equal ROWS, Dataset.load(File.join(directory, "a.#{type}")).to_a, type
      end
    end
  end

  def test_nested_values_from_polars
    rows = [{ messages: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }] }]
    # Polars dla Ruby 3.1 i 3.2 przyjmuje w zagnieżdżonych Hash tylko klucze String.
    frame = Polars::DataFrame.new(JSON.parse(JSON.generate(rows)))
    assert_equal rows, Dataset.from_polars(frame).to_a
    assert_equal rows, Dataset.from_polars(frame.lazy).to_a
  end

  def test_csv_column_types
    in_directory('a.csv' => "a,b,c,d,e\n1,1.5,01,True,\n-2,2,3,false,x\n,,4,,\n") do |directory|
      rows = Dataset.load(File.join(directory, 'a.csv')).to_a
      assert_equal [1, 1.5, 1.0, true, nil], rows[0].values
      assert_equal [-2, 2.0, 3.0, false, 'x'], rows[1].values
      assert_equal [nil, nil, 4.0, nil, nil], rows[2].values
    end
  end

  def test_directory_with_splits
    files = { 'data/train-00000-of-00002.jsonl' => numbers(0..1), 'data/train-00001-of-00002.jsonl' => numbers(2..3),
              'test.jsonl' => numbers(9..9), 'trainer.jsonl' => numbers(5..5) }
    in_directory(files) do |directory|
      assert_equal [0, 1, 2, 3], texts(Dataset.load(directory))
      assert_equal [9], texts(Dataset.load(directory, split: 'test'))
      assert_raises(ConfigurationError) { Dataset.load(directory, split: 'dev') }
    end
  end

  def test_mixture
    in_directory('a.jsonl' => numbers(0..9), 'b.jsonl' => numbers(10..13)) do |directory|
      paths = %w[a b].map { |name| File.join(directory, "#{name}.jsonl") }
      assert_equal 14, Dataset.mixture(paths.map { |path| { path: path } }).size
      # Zbiór b wyczerpuje się pierwszy: 4 wiersze to 3/4 mieszaniny.
      parts = paths.zip([1, 3]).map { |path, fraction| { path: path, fraction: fraction } }
      assert_equal [0, 10, 11, 12, 13], texts(Dataset.mixture(parts))
      assert_raises(ConfigurationError) { Dataset.mixture([parts.first, { path: paths.last }]) }
    end
  end

  def test_mixture_selects_columns
    in_directory('a.jsonl' => jsonl(ROWS), 'b.jsonl' => jsonl([{ prompt: 'x' }])) do |directory|
      first, second = %w[a b].map { |name| { path: File.join(directory, "#{name}.jsonl") } }
      assert_raises(ConfigurationError) { Dataset.mixture([first, second]) }
      mixed = Dataset.mixture([{ **first, columns: ['prompt'] }, second])
      assert_equal [%w[ala pies x], [:prompt]], [mixed.map { |row| row[:prompt] }, mixed.column_names]
    end
  end

  def test_train_test_split
    dataset = Dataset.new((0..9).map { |number| { text: number.to_s } })
    parts = dataset.train_test_split(test_size: 0.25, seed: 1)
    assert_equal [7, 3], parts.values.map(&:size)
    assert_equal (0..9).to_a, parts.values.flat_map { |part| texts(part) }.sort
    assert_equal texts(parts[:test]), texts(dataset.train_test_split(test_size: 3, seed: 1)[:test])
    [0, 10, 1.0].each { |size| assert_raises(ConfigurationError) { dataset.train_test_split(test_size: size) } }
  end

  def test_file_errors
    in_directory('a.txt' => 'x', 'a.json' => '{}') do |directory|
      %w[a.txt a.json].each { |name| assert_raises(ConfigurationError) { Dataset.load(File.join(directory, name)) } }
      assert_raises(Errno::ENOENT) { Dataset.load(File.join(directory, 'b.jsonl')) }
    end
  end
end
