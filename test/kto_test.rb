# frozen_string_literal: true

require_relative 'test_helper'

class KTOTest < Minitest::Test
  include TestSupport

  ROWS = [{ prompt: 'Niebo jest', completion: ' niebieskie', label: true },
          { prompt: 'Trawa jest', completion: ' czerwona', label: false },
          { prompt: '2+2=', completion: '4', label: true },
          { prompt: '2+3=', completion: 'pięć i pół', label: false }].freeze

  def trainer(model: tiny_model, rows: ROWS, extra: {}, **options)
    args = KTOConfig.new(learning_rate: 1e-2, per_device_train_batch_size: 2, logging_steps: 1, **options)
    KTOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: rows, args: args, **extra)
  end

  def preprocess(rows, shuffle: false, **options)
    KTOPreprocessor.new(tokenizer, KTOConfig.new(per_device_train_batch_size: 2, **options)).call(Dataset.new(rows),
                                                                                                  shuffle: shuffle)
  end

  def decode(ids)
    tokenizer.decode(ids, skip_special_tokens: false)
  end

  def test_preprocessing
    rows = preprocess(ROWS.first(3)).to_a
    assert_equal(['Niebo jest', ' niebieskie<|endoftext|>', ' czerwona<|endoftext|>'],
                 rows[0].values_at(:prompt_ids, :completion_ids, :kl_completion_ids).map { |ids| decode(ids) })
    assert_equal([true, false, true], rows.map { |row| row[:label] })
    # Ostatnia partia ma jeden wiersz, więc nie ma z czym go połączyć.
    assert_equal rows[2][:completion_ids], rows[2][:kl_completion_ids]
    refute preprocess(ROWS, loss_type: :apo_zero_unpaired).column?(:kl_completion_ids)
  end

  def test_pairs_become_labelled_rows
    rows = preprocess([{ prompt: 'a', chosen: 'b', rejected: 'c' }, { prompt: 'd', chosen: 'e', rejected: 'f' }]).to_a
    labels = rows.to_h { |row| [decode(row[:completion_ids])[0], row[:label]] }
    assert_equal({ 'b' => true, 'e' => true, 'c' => false, 'f' => false }, labels)
  end

  def test_long_prompts_are_dropped_and_rows_are_shuffled_once
    assert_equal 2, preprocess(ROWS, max_length: 6).size
    many = Array.new(20) { |index| { prompt: "#{index}:", completion: 'x', label: index.even? } }
    shuffled = preprocess(many, shuffle: true).to_a
    refute_equal preprocess(many).to_a, shuffled
    assert_equal shuffled, preprocess(many, shuffle: true).to_a
    subject = trainer(rows: many, extra: { eval_dataset: many })
    assert_equal(many.map { |row| row[:prompt] }, subject.eval_dataset.map { |row| decode(row[:prompt_ids]) })
    refute_equal(many.map { |row| row[:prompt] }, subject.train_dataset.map { |row| decode(row[:prompt_ids]) })
  end

  def test_collator
    rows = [{ prompt_ids: [1, 2], completion_ids: [3], kl_completion_ids: [6, 7], label: true, ref_logps: -1.0 },
            { prompt_ids: [4], completion_ids: [6, 7], kl_completion_ids: [3], label: false, ref_logps: -2.0 }]
    batch = KTOCollator.new(pad_token_id: 0).call(rows)
    assert_equal [[1, 2, 3], [4, 6, 7]], nested(batch[:input_ids])
    assert_equal [[1, 2, 6, 7], [4, 3, 0, 0]], nested(batch[:kl_input_ids])
    assert_equal [[0, 0, 1, 1], [0, 1, 0, 0]], nested(batch[:kl_completion_mask])
    assert_equal [-1.0, -2.0], flat(batch[:ref_logps])
    assert_equal [[1, 2], [4, 6]], nested(KTOCollator.new(pad_token_id: 0, max_length: 2).call(rows)[:input_ids])
  end

  def test_training_separates_good_and_bad_answers
    subject = trainer(num_train_epochs: 10)
    subject.train
    assert_in_delta 0.5, subject.log_history.first[:loss], 1e-5
    assert_operator subject.log_history.last[:loss], :<, 0.5
    entry = subject.evaluate(ROWS)
    assert_operator entry[:'eval_rewards/chosen'], :>, entry[:'eval_rewards/rejected']
  end

  def test_precomputed_reference_gives_the_same_training
    trainers = [false, true].map { |flag| trainer(precompute_ref_log_probs: flag, extra: { eval_dataset: ROWS }) }
    trainers.each(&:train)
    assert_values snapshot(trainers[0].model), snapshot(trainers[1].model), 1e-4
    losses = trainers.flat_map { |subject| [subject.evaluate[:eval_loss], subject.evaluate(ROWS)[:eval_loss]] }
    losses.each { |loss| assert_in_delta losses.first, loss, 1e-4 }
  end

  def test_resume_matches_uninterrupted_training
    Dir.mktmpdir do |directory|
      full = trainer(num_train_epochs: 3, save_steps: 3, output_dir: directory)
      full.train
      resumed = trainer(model: tiny_model(seed: 5), num_train_epochs: 3, extra: { ref_model: tiny_model })
      resumed.train(resume_from_checkpoint: File.join(directory, 'checkpoint-3'))
      assert_values snapshot(full.model), snapshot(resumed.model)
    end
  end

  def test_batch_with_only_good_answers
    good = ROWS.select { |row| row[:label] }
    subject = nil
    _, warning = capture_io { subject = trainer(rows: good, max_steps: 1) }
    assert_match(/2 desirable and 0 undesirable/, warning)
    subject.train
    assert_includes subject.log_history.last, :'rewards/chosen'
    refute_includes subject.log_history.last, :'rewards/rejected'
  end

  def test_balance_warning
    rows = [ROWS[0], ROWS[2], ROWS[1]]
    assert_match(/undesirable_weight/, capture_io { trainer(rows: rows) }.last)
    assert_empty capture_io { trainer(rows: rows, undesirable_weight: 2.0) }.last
    assert_empty capture_io { trainer }.last
  end

  def test_errors
    assert_raises(ConfigurationError) { trainer(rows: [{ prompt: 'a', completion: 'b' }]) }
    [{ loss_type: :bco }, { per_device_train_batch_size: 1 }, { beta: 0 },
     { sync_ref_model: true, precompute_ref_log_probs: true }].each do |options|
      assert_raises(ConfigurationError, options.inspect) { KTOConfig.new(**options) }
    end
    assert_equal 1,
                 KTOConfig.new(per_device_train_batch_size: 1,
                               loss_type: :apo_zero_unpaired).per_device_train_batch_size
  end
end
