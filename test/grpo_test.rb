# frozen_string_literal: true

require_relative 'test_helper'

class GRPOTest < Minitest::Test
  include TestSupport

  PROMPTS = %w[ala kot pies dom las].map { |text| { prompt: text, answer: text.upcase } }.freeze
  LETTERS = ->(completions:) { completions.map { |text| text.count('a').to_f } }
  LENGTHS = ->(completion_ids:) { completion_ids.map { |ids| ids.sum % 5 } }

  def trainer(model: tiny_model, rows: PROMPTS, reward_funcs: LENGTHS, extra: {}, **options)
    args = GRPOConfig.new(learning_rate: 1e-2, per_device_train_batch_size: 4, num_generations: 4,
                          max_completion_length: 5, logging_steps: 1, **options)
    GRPOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: rows, reward_funcs: reward_funcs, args: args,
                    **extra)
  end

  # Odpowiedzi podane z góry, po jednej na wiersz.
  def fixed(completion_ids, **columns)
    ->(prompts, _trainer) { { prompt_ids: prompts.map(&:bytes), completion_ids: completion_ids, **columns } }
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

  def test_steps_per_epoch
    assert_equal 5, trainer(num_train_epochs: 1).train.global_step
    # Dwa prompty na generowanie, piąty prompt zostaje pominięty.
    assert_equal 4, trainer(steps_per_generation: 2, num_train_epochs: 1).train.global_step
    assert_equal 8, trainer(steps_per_generation: 2, num_iterations: 2, num_train_epochs: 1).train.global_step
    assert_equal 3,
                 trainer(gradient_accumulation_steps: 2, steps_per_generation: 1, num_train_epochs: 1).train.global_step
  end

  # Nagrody środowisk (np. rbmujocogym_ai) i strat są tensorami.
  def test_tensor_rewards
    expected = [[1.5], [nil], [-2.0]]
    [T.tensor([1.5, Float::NAN, -2.0], dtype: :float64), T.tensor([[1.5], [Float::NAN], [-2.0]]),
     [T.tensor(1.5), nil, T.tensor([-2.0])], [1.5, Float::NAN, -2]].each do |rewards|
      functions = RewardFunctions.new(->(**) { rewards }, tokenizer: tokenizer)
      assert_equal expected, functions.call(completions: %w[a b c])
    end
    functions = RewardFunctions.new(->(**) { T.ones([3, 2]) }, tokenizer: tokenizer)
    assert_raises(ArgumentError) { functions.call(completions: %w[a b c]) }
    rewards = ->(completions:) { T.ones([completions.length]) }
    assert_equal 1, trainer(reward_funcs: rewards, max_steps: 1).train.global_step
  end

  def test_reused_completions
    calls = 0
    counting = lambda do |completions:|
      calls += 1
      completions.map(&:length)
    end
    trainer(reward_funcs: counting, steps_per_generation: 2, num_iterations: 2, num_train_epochs: 1).train
    assert_equal 2, calls
  end

  def test_resume_matches_uninterrupted_training
    Dir.mktmpdir do |directory|
      # Ostatni krok każdej epoki ma jedną partię zamiast dwóch, więc wznowienie po epoce sprawdza numer partii.
      options = { gradient_accumulation_steps: 2, steps_per_generation: 1, num_train_epochs: 3 }
      full = trainer(save_steps: 4, output_dir: directory, **options)
      full.train
      resumed = trainer(model: tiny_model(seed: 5), **options)
      resumed.train(resume_from_checkpoint: File.join(directory, 'checkpoint-4'))
      assert_values snapshot(full.model), snapshot(resumed.model)
      assert_equal full.completions, resumed.completions
    end
  end

  def test_evaluation
    subject = trainer(beta: 0.1, per_device_eval_batch_size: 4, num_generations_eval: 2, max_steps: 1)
    subject.train
    before = snapshot(subject.model)
    entry = subject.evaluate(PROMPTS.first(3))
    assert_includes entry, :'eval_rewards/reward_0/mean'
    assert_predicate entry[:eval_kl], :positive?
    assert_equal before, snapshot(subject.model)
    assert_raises(ConfigurationError) { trainer(per_device_eval_batch_size: 3).evaluate(PROMPTS) }
  end

  def test_reward_arguments
    received = nil
    reward = lambda do |**arguments|
      received = arguments
      arguments[:log_metric].call(:custom, 3.0)
      arguments[:answer].map(&:length)
    end
    subject = trainer(rows: PROMPTS.first(1), reward_funcs: { dopasowanie: reward },
                      extra: { rollout_func: fixed([[65], [66], [67], [68]], source: %w[a b c d]) })
    subject.train
    assert_equal ['ala'] * 4, received[:prompts]
    assert_equal ['ALA'] * 4, received[:answer]
    assert_equal %w[A B C D], received[:completions]
    assert_equal %w[a b c d], received[:source]
    assert_same subject, received[:trainer]
    log = subject.log_history.last
    assert_in_delta 3.0, log[:custom]
    assert_in_delta 3.0, log[:'rewards/dopasowanie/mean']
    assert_equal({ prompt: 'ala', completion: 'A', rewards: { 'dopasowanie' => 3.0 }, advantage: 0.0 },
                 subject.completions.first)
  end

  # Gradient nie zależy od nagrody tokenów, których model nie napisał.
  def test_environment_tokens_are_not_trained
    completions = [[65, 66, 67], [68, 69, 70], [71, 72, 73], [74, 75, 76]]
    run = lambda do |last, **columns|
      ids = completions.map { |row| [*row.first(2), last] }
      subject = trainer(rows: PROMPTS.first(1), reward_funcs: ->(completion_ids:) { completion_ids.map(&:first) },
                        extra: { rollout_func: fixed(ids, **columns) })
      subject.train
      [snapshot(subject.model), subject.log_history.last[:'completions/mean_length']]
    end
    masked = { env_mask: [[1, 1, 0]] * 4 }
    assert_equal run.call(80, **masked), run.call(90, **masked)
    assert_in_delta 2.0, run.call(80, **masked).last
    refute_equal run.call(80).first, run.call(90).first
  end

  def test_conversations
    seen = nil
    reward = lambda do |completions:|
      seen = completions
      completions.map { |messages| messages.first[:content].length }
    end
    subject = trainer(rows: [{ prompt: [{ role: 'user', content: 'Hej' }] }], reward_funcs: reward)
    subject.train
    assert_equal ['assistant'], seen.flatten.map { |message| message[:role] }.uniq
    rollout = Rollout.new(subject, nil)
    assert_includes rollout.stop_ids, tokenizer.end_of_turn_token_id
    assert_equal '<|im_end|>', tokenizer.decode([tokenizer.end_of_turn_token_id], skip_special_tokens: false)
  end

  def test_reward_model
    T.manual_seed(1)
    config = Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 16, num_attention_heads: 2,
                                           num_hidden_layers: 1)
    judge = Models::SequenceClassifier.new(config)
    subject = trainer(rows: PROMPTS.first(1), reward_funcs: [judge, LENGTHS],
                      extra: { rollout_func: fixed([[65], [66, 67], [68], [69]]) })
    subject.train
    row = subject.completions[1]
    direct = judge.forward(T.tensor([[*'ala'.bytes, 66, 67]]))
    assert_values flat(direct), row[:rewards].fetch('SequenceClassifier')
  end

  def test_missing_rewards
    subject = trainer(rows: PROMPTS.first(1), reward_funcs: ->(completions:) { [nil] * completions.length })
    before = snapshot(subject.model)
    _, warning = capture_io { subject.train }
    assert_match(/returned nil/, warning)
    refute_includes subject.log_history.last, :reward
    assert(snapshot(subject.model).flatten.all?(&:finite?))
    assert_values before, snapshot(subject.model)
  end

  def test_reference_model_is_kept
    subject = trainer(beta: 0.1, max_steps: 2)
    before = snapshot(subject.ref_model)
    subject.train
    assert_equal before, snapshot(subject.ref_model)
    refute_equal before, snapshot(subject.model)
    assert_nil trainer.ref_model
  end

  def test_sampling_is_reproducible
    generate = lambda do |seed|
      tiny_model.generate_batch([[1, 2], [3]], max_new_tokens: 6, temperature: 1.0, generator: T::Generator.new(seed))
    end
    assert_equal generate.call(1), generate.call(1)
    refute_equal generate.call(1), generate.call(2)
  end

  def test_batch_generation_matches_single_prompts
    model = tiny_model(num_key_value_heads: 1)
    prompts = [[1, 2, 3, 4], [5], [6, 7]]
    assert_equal prompts.map { |ids| model.generate(ids, max_new_tokens: 6) },
                 model.generate_batch(prompts, max_new_tokens: 6)
  end

  def test_errors
    assert_raises(ConfigurationError) { trainer(rows: [{ text: 'a' }]) }
    assert_raises(ConfigurationError) { trainer(rows: PROMPTS.first(1), steps_per_generation: 2).train }
    assert_raises(ConfigurationError) { trainer(reward_funcs: []) }
    assert_raises(ConfigurationError) { trainer(reward_funcs: 'reward') }
    assert_raises(ConfigurationError) { trainer(reward_weights: [1.0, 2.0]) }
    assert_raises(ArgumentError) { trainer(reward_funcs: ->(**) { [1.0] }).train }
    assert_raises(ArgumentError) { trainer(extra: { rollout_func: ->(*) { { prompt_ids: [] } } }).train }
  end

  def test_config_errors
    [{ num_generations: 1 }, { num_generations: 3 }, { loss_type: :ppo }, { temperature: 0 }, { top_p: 0.0 },
     { top_entropy_quantile: 0 }, { sync_ref_model: true }, { generation_batch_size: 12 },
     { generation_batch_size: 16, steps_per_generation: 2 }].each do |options|
      assert_raises(ConfigurationError, options.inspect) do
        GRPOConfig.new(per_device_train_batch_size: 8, num_generations: 8, **options)
      end
    end
  end
end
