# frozen_string_literal: true

require_relative 'test_helper'

class ExperimentalTest < Minitest::Test
  include TestSupport

  PROMPTS = %w[ala kot pies dom].map { |text| { prompt: text } }.freeze
  ANSWERS = PROMPTS.map { |row| { **row, completion: ' tak' } }.freeze
  PAIRS = PROMPTS.map { |row| { **row, chosen: ' tak', rejected: ' nie wiem' } }.freeze
  LETTERS = ->(completions:) { completions.map { |text| text.count('a').to_f } }

  BUILDERS = {
    distillation: [DistillationTrainer, DistillationConfig, PROMPTS], gkd: [GKDTrainer, GKDConfig, ANSWERS],
    orpo: [ORPOTrainer, ORPOConfig, PAIRS], cpo: [CPOTrainer, CPOConfig, PAIRS],
    online_dpo: [OnlineDPOTrainer, OnlineDPOConfig, PROMPTS]
  }.freeze

  def trainer(kind, model: tiny_model, rows: nil, extra: {}, **options)
    type, config, default_rows = BUILDERS.fetch(kind)
    options = { max_completion_length: 6, **options } unless %i[orpo cpo].include?(kind)
    extra = { teacher_model: tiny_model(seed: 9), **extra } if %i[distillation gkd].include?(kind)
    extra = { reward_funcs: LETTERS, ref_model: tiny_model, **extra } if kind == :online_dpo
    args = config.new(learning_rate: 1e-2, per_device_train_batch_size: 2, logging_steps: 1, **options)
    type.new(model: model, tokenizer: tokenizer, train_dataset: rows || default_rows, args: args, **extra)
  end

  # Nauczyciel z wyraźnie nierównym rozkładem tokenów.
  def sharp_teacher
    model = tiny_model(seed: 9)
    T::NoGradGuard.new { Models.named(model)['lm_head.weight'].mul_(20) }
    model
  end

  def mean(logs, name) = logs.sum { |entry| entry.fetch(name) } / logs.length

  BUILDERS.each_key do |kind|
    define_method(:"test_#{kind}_resume_matches_uninterrupted_training") do
      Dir.mktmpdir do |directory|
        full = trainer(kind, num_train_epochs: 2, save_steps: 3, output_dir: directory)
        full.train
        resumed = trainer(kind, model: tiny_model(seed: 5), num_train_epochs: 2)
        resumed.train(resume_from_checkpoint: File.join(directory, 'checkpoint-3'))
        assert_equal 4, resumed.global_step
        assert_values snapshot(full.model), snapshot(resumed.model)
      end
    end

    define_method(:"test_#{kind}_evaluation_does_not_train") do
      subject = trainer(kind, max_steps: 1, per_device_eval_batch_size: 2)
      subject.train
      before = snapshot(subject.model)
      assert_predicate subject.evaluate(BUILDERS.fetch(kind).last.first(3))[:eval_loss], :finite?
      assert_equal before, snapshot(subject.model)
    end

    define_method(:"test_#{kind}_trains_only_the_adapter") do
      model = tiny_model
      before = flat(model.forward(T.tensor([[5, 6, 7]])))
      trainer(kind, model: model, max_steps: 2, extra: { peft_config: LoraConfig.new(r: 4) }).train
      refute_equal before, flat(model.forward(T.tensor([[5, 6, 7]])))
      model.without_adapter { assert_values before, model.forward(T.tensor([[5, 6, 7]])) }
    end
  end

  def test_divergence
    student, teacher = [[0.2, 0.8], [0.6, 0.4]].map { |values| T.tensor([values]).log }
    kl = ->(from, to) { from.zip(to).sum { |left, right| left * Math.log(left / right) } }
    assert_values [kl.call([0.6, 0.4], [0.2, 0.8])], Teacher.divergence(student, teacher, 0.0)
    assert_values [kl.call([0.2, 0.8], [0.6, 0.4])], Teacher.divergence(student, teacher, 1.0)
    # Mieszanina 0.75 ucznia i 0.25 nauczyciela.
    expected = (0.25 * kl.call([0.6, 0.4], [0.3, 0.7])) + (0.75 * kl.call([0.2, 0.8], [0.3, 0.7]))
    assert_values [expected], Teacher.divergence(student, teacher, 0.25)
    assert_values [0.0], Teacher.divergence(student, student, 0.5)
  end

  def test_student_approaches_the_teacher
    { distillation: {}, gkd: { lmbda: 1.0 } }.each do |kind, options|
      subject = trainer(kind, max_steps: 120, beta: 0.5, extra: { teacher_model: sharp_teacher }, **options)
      before = snapshot(subject.teacher_model)
      subject.train
      logs = subject.log_history
      assert_operator mean(logs.last(5), :loss), :<, mean(logs.first(5), :loss) * 0.7, kind
      assert_equal before, snapshot(subject.teacher_model)
    end
  end

  # Wartość skrajna lmbda i seq_kd wskazują, kto pisze odpowiedzi.
  def test_gkd_answers
    rows = [{ prompt_ids: [70, 71], completion_ids: [72] }] * 2
    written = lambda do |**options|
      subject = trainer(:gkd, temperature: 1e-6, **options)
      answers = subject.send(:answered, rows, Random.new(0)).map { |row| row[:completion_ids] }
      expected = [subject.model, subject.teacher_model].map { |model| model.generate([70, 71], max_new_tokens: 6) }
      [answers.first, *expected]
    end
    answer, student, = written.call(lmbda: 1.0)
    assert_equal student, answer
    answer, _, teacher = written.call(lmbda: 0.0, seq_kd: true)
    assert_equal teacher, answer
    assert_equal [72], written.call(lmbda: 0.0).first
  end

  def test_gkd_conversations
    messages = [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }, { role: 'user', content: 'c' },
                { role: 'assistant', content: 'tak' }]
    subject = trainer(:gkd, rows: [{ messages: messages }], lmbda: 0.0, max_steps: 1)
    row = subject.train_dataset[0]
    assert_includes tokenizer.decode(row[:completion_ids]), 'tak'
    refute_includes tokenizer.decode(row[:prompt_ids]), 'tak'
    subject.train
    assert_predicate subject.log_history.last[:loss], :finite?
  end

  def test_preference_trainers_prefer_chosen
    [[:orpo, {}], [:cpo, {}], [:cpo, { loss_type: :alphapo, alpha: 0.25 }]].each do |kind, options|
      subject = trainer(kind, max_steps: 40, **options)
      subject.train
      assert_operator mean(subject.log_history.last(5), :'rewards/margins'), :>,
                      mean(subject.log_history.first(3), :'rewards/margins'), kind
      assert_in_delta 1.0, subject.log_history.last[:'rewards/accuracies']
    end
  end

  def test_online_dpo_raises_scores
    subject = trainer(:online_dpo, rows: [{ prompt: 'x' }] * 32, max_steps: 60, per_device_train_batch_size: 32,
                                   max_completion_length: 10, beta: 0.3)
    subject.train
    logs = subject.log_history
    assert_operator mean(logs.last(10), :'objective/scores'), :>, mean(logs.first(10), :'objective/scores') + 0.5
    assert_equal 64, subject.completions.length
    assert_equal %w[completion prompt rewards], subject.completions.first.keys.map(&:to_s).sort
  end

  def test_online_dpo_tie_prefers_the_first_completion
    subject = trainer(:online_dpo)
    ranked = subject.send(:ranked, [1.0, 1.0, 0.0, 2.0])
    assert_equal([[0.0, 3.0], [1.0, 2.0]], ranked.values_at(:chosen, :rejected).map { |places| flat(places) })
  end

  def test_missing_score_counts_as_zero
    subject = trainer(:online_dpo, max_steps: 1, extra: { reward_funcs: ->(completions:) { completions.map { nil } } })
    capture_io { subject.train }
    assert_in_delta 0.0, subject.log_history.last[:'objective/scores']
  end

  def test_online_dpo_beta_of_every_epoch
    subject = trainer(:online_dpo, beta: [0.5, 0.2], num_train_epochs: 3)
    subject.train
    assert_equal([0.5, 0.5, 0.2, 0.2, 0.2, 0.2], subject.log_history.map { |entry| entry[:beta] })
    assert_raises(ConfigurationError) { OnlineDPOConfig.new(beta: [0.1, 0]) }
    assert_raises(ConfigurationError) { OnlineDPOConfig.new(beta: []) }
  end

  def test_log_completions
    Dir.mktmpdir do |directory|
      %i[online_dpo distillation].each_with_index do |kind, index|
        path = File.join(directory, index.to_s)
        output, = capture_io do
          trainer(kind, max_steps: 2, log_completions: true, num_completions_to_print: 1, output_dir: path).train
        end
        assert_equal(%w[[1] [2]], output.lines.map { |line| line[/\A\[\d\]/] })
        rows = File.readlines(File.join(path, 'completions.jsonl')).map { |line| JSON.parse(line) }
        assert_equal((kind == :online_dpo ? [1] * 4 : [1] * 2) + (kind == :online_dpo ? [2] * 4 : [2] * 2),
                     rows.map { |row| row['step'] })
      end
    end
  end

  def test_config_errors
    [[DistillationConfig, { beta: 1.5 }], [GKDConfig, { lmbda: -0.1 }], [GKDConfig, { beta: 2 }],
     [CPOConfig, { loss_type: :nll }], [ORPOConfig, { beta: 0 }], [OnlineDPOConfig, { loss_type: :hinge }],
     [OnlineDPOConfig, { temperature: 0 }]].each do |config, options|
      assert_raises(ConfigurationError, options.inspect) { config.new(**options) }
    end
  end

  def test_trainer_errors
    model = tiny_model
    small = Models::CausalLM.new(Models::TransformerConfig.new(vocab_size: 9, hidden_size: 16, num_hidden_layers: 1,
                                                               num_attention_heads: 2))
    [model, small].each do |teacher|
      assert_raises(ConfigurationError) { trainer(:distillation, model: model, extra: { teacher_model: teacher }) }
    end
    assert_raises(ConfigurationError) { trainer(:gkd, rows: PROMPTS) }
    assert_raises(ConfigurationError) { trainer(:online_dpo, reward_weights: [1.0, 2.0]) }
  end
end
