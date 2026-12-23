# frozen_string_literal: true

require_relative 'test_helper'
require 'rbtransformersrl_ai/cli'

# Sprawdza docs/zgodnosc-z-trl.md: czy wymienia wszystkie nazwy i opcje TRL i czy podane odpowiedniki istnieją.
class ApiTest < Minitest::Test
  include TestSupport

  ROOT = File.expand_path('..', __dir__)
  API = JSON.parse(File.read(File.join(ROOT, 'test/fixtures/trl_api.json')))
  # Nagłówek => wiersze tabeli; komórka z nazwami w `` to ich tablica.
  TABLES = File.read(File.join(ROOT, 'docs/zgodnosc-z-trl.md')).split(/^##+ /).drop(1).to_h do |section|
    rows = section.lines.grep(/\A\| /).drop(1).map do |line|
      line.strip.delete_prefix('|').delete_suffix('|').split('|').map(&:strip)
    end
    [section.lines.first.strip, rows]
  end.freeze

  def names(cell) = cell.scan(/`([^`]+)`/).flatten

  { 'Moduł `trl`' => 'names', 'Moduł `trl.rewards`' => 'rewards',
    'Moduł `trl.experimental`' => 'experimental' }.each do |title, key|
    define_method(:"test_#{key}") do
      rows = TABLES.fetch(title)
      assert_equal API[key].sort, rows.flat_map { |row| names(row[0]) }.sort
      rows.each do |original, ruby, reason|
        next refute_empty(reason, original) if ruby == '—'

        constant, method = names(ruby).first.split('.')
        owner = RbTransformersRLAI.const_get(constant)
        assert_respond_to owner, method if method
      end
    end
  end

  def missing_everywhere
    TABLES.fetch('Bez odpowiednika').flat_map { |row| names(row[0]) }
  end

  def missing_in(config)
    TABLES.fetch('W pojedynczych konfiguracjach').select { |row| names(row[0]) == [config] }
          .flat_map { |row| names(row[1]) }
  end

  def different_in(config)
    TABLES.fetch('Inne wartości domyślne').select { |row| ['każda', "`#{config}`"].include?(row[0]) }
          .to_h { |row| [names(row[1]).first, names(row[2]).first] }
  end

  API['options'].each do |config, original|
    define_method(:"test_options_of_#{config}") do
      options = RbTransformersRLAI.const_get(config).options.transform_keys(&:to_s)
      missing = original.keys - options.keys
      listed = missing_everywhere + missing_in(config)
      assert_empty(missing.reject { |name| listed.any? { |pattern| File.fnmatch(pattern, name) } })
      assert_empty options.keys & listed.flat_map { |pattern| missing_everywhere.include?(pattern) ? [pattern] : [] }
      assert_equal missing_in(config), missing_in(config) & missing

      different = (original.keys & options.keys).reject { |name| same?(original[name], options[name]) }
      different.each { |name| assert_equal JSON.generate(original[name]), different_in(config)[name], name }
    end
  end

  def same?(original, ruby)
    ruby = ruby.map(&:to_s) if ruby.is_a?(Array) && ruby.first.is_a?(Symbol)
    ruby = ruby.to_s if ruby.is_a?(Symbol)
    original == ruby
  end

  def test_option_missing_everywhere_is_used_by_trl
    original = API['options'].values.flat_map(&:keys).uniq
    assert_empty(missing_everywhere.reject { |pattern| original.any? { |name| File.fnmatch(pattern, name) } })
  end

  def test_apply_chat_template
    API['chat'].each do |entry|
      example, expected = entry.values_at('example', 'result').map { |value| Dataset.symbolize(value) }
      assert_equal expected, DataUtils.maybe_apply_chat_template(example, tokenizer)
    end
    text = { prompt: 'a', completion: 'b' }
    assert_same text, DataUtils.maybe_apply_chat_template(text, tokenizer)
    assert_raises(ArgumentError) { DataUtils.apply_chat_template({ tekst: 'a' }, tokenizer) }
    assert_raises(ArgumentError) do
      DataUtils.apply_chat_template({ prompt: [{ role: 'system', content: 'a' }] }, tokenizer)
    end
  end

  def test_maybe_unpair
    pairs = Dataset.new([{ prompt: 'a', chosen: 'b', rejected: 'c' }])
    assert_equal([true, false], DataUtils.maybe_unpair_preference_dataset(pairs).map { |row| row[:label] })
    rated = Dataset.new([{ prompt: 'a', completion: 'b', label: true }])
    assert_same rated, DataUtils.maybe_unpair_preference_dataset(rated)
  end
end
