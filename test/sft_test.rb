# frozen_string_literal: true

require_relative 'test_helper'

class SftTest < Minitest::Test
  include TestSupport

  CHAT = [{ role: 'user', content: 'Hej' }, { role: 'assistant', content: 'Cześć' }].freeze

  def prepare(rows, formatting_func: nil, **options)
    SFTPreprocessor.new(tokenizer, SFTConfig.new(**options), formatting_func: formatting_func)
                   .call(Dataset.new(rows))
  end

  # Tekst tokenów, z których liczona jest strata.
  def learned(row)
    tokenizer.decode(row[:labels].reject { |label| label == IGNORE_INDEX }, skip_special_tokens: false)
  end

  def test_text_gets_one_eos
    rows = prepare([{ text: 'a' }, { text: "b#{tokenizer.eos_token}" }])
    assert_equal(['a<|endoftext|>', 'b<|endoftext|>'], rows.map { |row| learned(row) })
  end

  def test_completion_only
    rows = [{ prompt: 'pyt', completion: 'odp' }]
    assert_equal 'odp<|endoftext|>', learned(prepare(rows)[0])
    assert_equal 'pytodp<|endoftext|>', learned(prepare(rows, completion_only_loss: false)[0])
  end

  def test_conversational_completion
    rows = [{ prompt: CHAT.first(1), completion: CHAT.last(1) }]
    assert_equal "Cześć<|im_end|>\n", learned(prepare(rows)[0])
    assert_equal 'Cześć<|im_end|>', learned(prepare(rows, assistant_only_loss: true)[0])
  end

  def test_assistant_only
    assert_equal 'Cześć<|im_end|>', learned(prepare([{ messages: CHAT }], assistant_only_loss: true)[0])
    assert_raises(ConfigurationError) { prepare([{ messages: CHAT.first(1) }], assistant_only_loss: true) }
  end

  def test_from_value_and_formatting_function
    converted = prepare([{ conversations: [{ from: 'user', value: 'Hej' }] }])
    assert_includes learned(converted[0]), "user\nHej"
    formatted = prepare([{ a: 1, b: 2 }], formatting_func: ->(row) { "#{row[:a]}+#{row[:b]}" })
    assert_equal '1+2<|endoftext|>', learned(formatted[0])
  end

  def test_truncation_drops_examples_without_labels
    rows = [{ prompt: 'abcd', completion: 'e' }, { prompt: 'a', completion: 'bcdef' }]
    kept = prepare(rows, max_length: 4)
    assert_equal(['bcd'], kept.map { |row| learned(row) })
    ends = prepare(rows, max_length: 4, truncation_mode: :keep_end)
    assert_equal(['e<|endoftext|>', 'def<|endoftext|>'], ends.map { |row| learned(row) })
  end

  def test_missing_column
    error = assert_raises(ConfigurationError) { prepare([{ body: 'x' }]) }
    assert_match(/text/, error.message)
  end

  def test_collator_pads
    batch = SFTCollator.new(pad_token_id: 0).call([{ input_ids: [1, 2, 3] }, { input_ids: [4, 5], labels: [-100, 5] }])
    assert_equal [[1, 2, 3], [4, 5, 0]], nested(batch[:input_ids])
    assert_equal [[1, 2, 3], [-100, 5, -100]], nested(batch[:labels])
    assert_equal [[1, 1, 1], [1, 1, 0]], nested(batch[:attention_mask])
  end

  def test_collator_without_padding
    batch = SFTCollator.new(pad_token_id: 0, padding_free: true).call([{ input_ids: [1, 2, 3] }, { input_ids: [4, 5] }])
    assert_equal [[1, 2, 3, 4, 5]], nested(batch[:input_ids])
    assert_equal [[0, 1, 2, 0, 1]], nested(batch[:position_ids])
    assert_equal [[-100, 2, 3, -100, 5]], nested(batch[:labels])
    refute batch.key?(:attention_mask)
  end

  def test_collator_with_packed_rows
    rows = [{ input_ids: [1, 2, 3], labels: [1, 2, 3], seq_lengths: [2, 1] },
            { input_ids: [4], labels: [4], seq_lengths: [1] }]
    batch = SFTCollator.new(pad_token_id: 0).call(rows)
    assert_equal [[0, 1, 0], [0, 0, 1]], nested(batch[:position_ids])
    assert_equal [[-100, 2, -100], [-100, -100, -100]], nested(batch[:labels])
  end

  def test_batch_layouts_give_the_same_loss
    rows = [{ text: 'ala ma kota' }, { text: 'kot' }, { text: 'pies je' }]
    losses = [{}, { padding_free: true }, { packing: true, max_length: 16 }, { pad_to_multiple_of: 8 }].map do |options|
      args = SFTConfig.new(max_steps: 1, **options)
      SFTTrainer.new(model: tiny_model, tokenizer: tokenizer, train_dataset: rows, args: args).train.training_loss
    end
    losses.each { |loss| assert_in_delta losses.first, loss, 1e-5 }
  end

  def test_eval_packing
    texts = Dataset.new([{ text: 'ala' }, { text: 'kot' }, { text: 'pies' }])
    sizes = [nil, true, false].map do |eval_packing|
      args = SFTConfig.new(packing: true, max_length: 32, eval_packing: eval_packing)
      subject = SFTTrainer.new(model: tiny_model, tokenizer: tokenizer, train_dataset: texts, eval_dataset: texts,
                               args: args)
      [subject.train_dataset.size, subject.eval_dataset.size]
    end
    assert_equal [[1, 1], [1, 1], [1, 3]], sizes
  end

  def test_learns_the_text
    model = tiny_model(hidden_size: 32)
    args = SFTConfig.new(max_steps: 60, learning_rate: 1e-2)
    SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: [{ text: 'Ala ma kota.' }], args: args).train
    tokens = model.generate(tokenizer.encode('Ala').ids, max_new_tokens: 20, eos_token_id: tokenizer.eos_token_id)
    assert_equal ' ma kota.', tokenizer.decode(tokens)
  end
end
