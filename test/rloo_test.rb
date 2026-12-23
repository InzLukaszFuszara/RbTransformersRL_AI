# frozen_string_literal: true

require_relative 'test_helper'

class RLOOTest < Minitest::Test
  include TestSupport

  PROMPTS = %w[ala kot pies dom].map { |text| { prompt: text } }.freeze
  LETTERS = ->(completions:) { completions.map { |text| text.count('a').to_f } }
  LENGTHS = ->(completion_ids:) { completion_ids.map { |ids| ids.sum % 5 } }

  def trainer(model: tiny_model, rows: PROMPTS, reward_funcs: LENGTHS, extra: {}, **options)
    args = RLOOConfig.new(learning_rate: 1e-2, per_device_train_batch_size: 4, num_generations: 4,
                          max_completion_length: 5, logging_steps: 1, **options)
    RLOOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: rows, reward_funcs: reward_funcs, args: args,
                    **extra)
  end

  def advantages(scores, size, penalties: [0.0] * scores.length, **options)
    rows = scores.map { |score| [score] }
    LeaveOneOut.new(weights: [1.0], **options).call(rows, group_size: size, penalties: penalties)
  end

  def test_leave_one_out
    result = advantages([1.0, 2.0, 6.0, 5.0, 5.0, 5.0], 3)
    assert_values [-3.0, -1.5, 4.5, 0.0, 0.0, 0.0], result.advantages
    assert_values([1.0, 0.0], advantages([1.0, 0.5], 2, penalties: [0.0, 0.5]).advantages.map do |value|
      value.clamp(0, 1)
    end)
    assert_values [-2.0, 2.0], advantages([-9.0, 9.0], 2, clip: [-1, 1]).advantages
    assert_values [0.0, 0.0], advantages([3.0, 4.0], 1).advantages
  end

  def test_leave_one_out_without_some_rewards
    assert_values [-2.0, 0.0, 2.0], advantages([1.0, nil, 3.0], 3).advantages
    assert_values [0.0, 0.0], advantages([1.0, nil], 2).advantages
    assert_values [0.0, 0.0], advantages([nil, nil], 2, normalize: true).advantages
  end

  def test_normalized_advantages
    values = advantages([1.0, 2.0, 6.0, 0.0], 2, normalize: true).advantages
    assert_in_delta 0.0, values.sum, 1e-6
    assert_in_delta 1.0, Math.sqrt(values.sum { |value| value**2 } / 3), 1e-3
  end

  def test_reward_grows
    trained = trainer(rows: [{ prompt: 'x' }] * 8, reward_funcs: LETTERS, per_device_train_batch_size: 32,
                      num_generations: 8, max_completion_length: 12, max_steps: 60)
    trained.train
    first, last = trained.log_history.each_slice(20).to_a.values_at(0, -1).map do |logs|
      logs.sum { |entry| entry[:reward] } / logs.length
    end
    assert_operator last, :>, first + 1
  end

  def test_resume_matches_uninterrupted_training
    Dir.mktmpdir do |directory|
      # Kara KL porównuje z modelem sprzed treningu, więc wznowiony trener dostaje go osobno.
      options = { num_train_epochs: 2, extra: { ref_model: tiny_model } }
      full = trainer(save_steps: 4, output_dir: directory, **options)
      full.train
      resumed = trainer(model: tiny_model(seed: 5), **options, extra: { ref_model: tiny_model })
      resumed.train(resume_from_checkpoint: File.join(directory, 'checkpoint-4'))
      assert_values snapshot(full.model), snapshot(resumed.model)
      assert_equal full.completions, resumed.completions
    end
  end

  def test_evaluation_does_not_train
    subject = trainer(max_steps: 1, per_device_eval_batch_size: 4, num_generations_eval: 2)
    subject.train
    before = snapshot(subject.model)
    entry = subject.evaluate(PROMPTS.first(2))
    assert_predicate entry[:eval_loss], :finite?
    assert_operator entry[:eval_kl].abs, :>, 0
    assert_equal before, snapshot(subject.model)
  end

  def test_reference_model
    assert_nil trainer(beta: 0.0).ref_model
    subject = trainer(max_steps: 2)
    before = snapshot(subject.ref_model)
    subject.train
    assert_equal before, snapshot(subject.ref_model)
    refute_equal before, snapshot(subject.model)
  end

  def test_accuracy_reward_with_dataset_column
    rollout = lambda { |prompts, _|
      { prompt_ids: prompts.map(&:bytes), completion_ids: %w[4 5 2+2 x].map do |text|
        "\\boxed{#{text}}".bytes
      end }
    }
    subject = trainer(rows: [{ prompt: '2+2', solution: '$4$' }], reward_funcs: Rewards.method(:accuracy_reward),
                      extra: { rollout_func: rollout }, max_steps: 1)
    subject.train
    assert_equal([1.0, 0.0, 1.0, 0.0], subject.completions.map { |row| row[:rewards].fetch('accuracy_reward') })
  end

  def test_config_errors
    [{ reward_clip_range: [1] }, { reward_clip_range: [2, 1] }, { num_generations: 1 }, { num_generations: 3 },
     { temperature: 0 }].each do |options|
      assert_raises(ConfigurationError, options.inspect) do
        RLOOConfig.new(per_device_train_batch_size: 8, num_generations: 2, **options)
      end
    end
  end
end
