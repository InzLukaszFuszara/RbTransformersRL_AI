# frozen_string_literal: true

require_relative 'test_helper'

class DataTest < Minitest::Test
  include TestSupport

  def test_dataset_symbolizes_nested_keys
    dataset = Dataset.new([{ 'messages' => [{ 'role' => 'user', 'content' => 'a' }], 'ids' => [1, 2] }])
    assert_equal({ messages: [{ role: 'user', content: 'a' }], ids: [1, 2] }, dataset[0])
    assert_equal %i[messages ids], dataset.column_names
  end

  def test_dataset_from_jsonl
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'data.jsonl')
      File.write(path, "{\"text\": \"zażółć\"}\n\n{\"text\": \"b\"}\n")
      assert_equal [{ text: 'zażółć' }, { text: 'b' }], Dataset.from_jsonl(path).to_a
    end
  end

  def test_dataset_operations
    dataset = Dataset.new((1..5).map { |n| { n: n, extra: 0 } })
    assert_equal([2, 4], dataset.filter_rows { |row| row[:n].even? }.map { |row| row[:n] })
    assert_equal [:n], dataset.select_columns(:n).column_names
    assert_equal dataset.shuffle(seed: 1).to_a, dataset.shuffle(seed: 1).to_a
    assert_equal(dataset.to_a, dataset.shuffle(seed: 1).sort_by { |row| row[:n] })
    assert_empty Dataset.new([]).column_names
  end

  def test_conversational
    assert DataUtils.conversational?({ prompt: [{ role: 'user', content: 'a' }] })
    refute DataUtils.conversational?({ prompt: 'a' })
    refute DataUtils.conversational?({ other: [{ role: 'user' }] })
    refute DataUtils.conversational?({ prompt: [] })
  end

  def test_chatml_conversion
    example = { conversations: [{ from: 'user', value: 'Hej' }], id: 3 }
    assert DataUtils.conversational_from_value?(example)
    assert_equal({ messages: [{ role: 'user', content: 'Hej' }], id: 3 }, DataUtils.maybe_convert_to_chatml(example))
  end

  def test_extract_prompt_from_messages
    question = { role: 'user', content: '?' }
    yes = { role: 'assistant', content: 'tak' }
    no = { role: 'assistant', content: 'nie' }
    result = DataUtils.maybe_extract_prompt({ chosen: [question, yes], rejected: [question, no] })
    assert_equal({ prompt: [question], chosen: [yes], rejected: [no] }, result)
    assert_same result, DataUtils.maybe_extract_prompt(result)
  end

  def test_text_prompt_is_replaced_for_messages
    question = { role: 'user', content: '?' }
    row = { prompt: '?', chosen: [question, { role: 'assistant', content: 'a' }],
            rejected: [question, { role: 'assistant', content: 'b' }] }
    assert_equal [question], DataUtils.maybe_extract_prompt(row)[:prompt]
  end

  def test_extract_prompt_rejects_empty_answers
    assert_raises(ArgumentError) { DataUtils.extract_prompt({ chosen: '', rejected: 'a' }) }
  end

  def test_unpair
    dataset = Dataset.new([{ prompt: 'p', chosen: 'c', rejected: 'r', id: 1 }])
    assert_equal [{ prompt: 'p', id: 1, completion: 'c', label: true },
                  { prompt: 'p', id: 1, completion: 'r', label: false }],
                 DataUtils.unpair_preference_dataset(dataset).to_a
  end

  def test_packing_examples_from_trl_documentation
    dataset = Dataset.new([[1, 2, 3, 4, 5], [6, 7], [8, 9, 10], [11]].map { |ids| { input_ids: ids } })
    packed = Packing.pack_dataset(dataset, 4)
    assert_equal([[1, 2, 3, 4], [8, 9, 10, 11], [6, 7]], packed.map { |row| row[:input_ids] })
    assert_equal([[4], [3, 1], [2]], packed.map { |row| row[:seq_lengths] })
    split = Packing.pack_dataset(dataset, 4, strategy: :bfd_split)
    assert_equal([[1, 2, 3, 4], [8, 9, 10, 5], [6, 7, 11]], split.map { |row| row[:input_ids] })
  end

  def test_packing_validation
    assert_raises(ArgumentError) { Packing.pack_dataset(Dataset.new([{ a: [1] }]), 4, strategy: :other) }
    assert_raises(ArgumentError) { Packing.pack_dataset(Dataset.new([{ a: [1], b: [1, 2] }]), 4) }
    assert_raises(TypeError) { Packing.pack_dataset(Dataset.new([{ a: 'x' }]), 4) }
  end
end
