# frozen_string_literal: true

require_relative 'test_helper'

class TrainerTest < Minitest::Test
  include TestSupport

  def live_tensors = ObjectSpace.each_object(T::Tensor).count

  # Ruby nie widzi rozmiaru tensorów, więc bez zwalniania pamięć rosłaby z każdym krokiem.
  def test_tensors_do_not_pile_up
    counts = []
    counter = Class.new(Callback) { define_method(:on_step_end) { |_| counts << ObjectSpace.each_object(T::Tensor).count } }
    SFTTrainer.new(model: tiny_model, tokenizer: tokenizer, train_dataset: [{ text: 'ala ma kota' }],
                   callbacks: [counter.new], args: SFTConfig.new(max_steps: 40)).train
    assert_operator counts.last, :<, counts[4] + 100
    before = live_tensors
    tiny_model.generate([5, 6, 7], max_new_tokens: 200)
    assert_operator live_tensors, :<, before + 2000
  end

  ROWS = %w[ala kot pies dom las].map { |text| { text: text } }.freeze

  class Recorder < RbTransformersRLAI::Callback
    attr_reader :events

    def initialize
      super
      @events = []
    end

    def on_step_end(trainer) = @events << [:step, trainer.global_step]
    def on_log(_trainer, entry) = @events << [:log, entry[:step]]
    def on_save(_trainer, directory) = @events << [:save, File.basename(directory)]
  end

  def trainer(model: tiny_model, callbacks: [], eval_dataset: nil, **options)
    args = SFTConfig.new(learning_rate: 1e-2, per_device_train_batch_size: 2, **options)
    SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: ROWS, eval_dataset: eval_dataset,
                   callbacks: callbacks, args: args)
  end

  def test_epochs_and_steps
    assert_equal 6, trainer(num_train_epochs: 2).train.global_step
    assert_equal 4, trainer(num_train_epochs: 2, gradient_accumulation_steps: 2).train.global_step
    assert_equal 5, trainer(max_steps: 5).train.global_step
    assert_equal 5, trainer(num_train_epochs: 1.5).train.global_step
  end

  def test_gradient_accumulation_matches_a_larger_batch
    large = trainer(per_device_train_batch_size: 5, max_steps: 3)
    small = trainer(per_device_train_batch_size: 1, gradient_accumulation_steps: 5, max_steps: 3)
    [large, small].each(&:train)
    assert_values snapshot(large.model), snapshot(small.model), 1e-4
  end

  def test_resume_matches_uninterrupted_training
    Dir.mktmpdir do |directory|
      full = trainer(max_steps: 7, save_steps: 4, output_dir: directory)
      full.train
      resumed = trainer(model: tiny_model(seed: 5), max_steps: 7)
      resumed.train(resume_from_checkpoint: File.join(directory, 'checkpoint-4'))
      assert_equal 7, resumed.global_step
      assert_values snapshot(full.model), snapshot(resumed.model)
      assert_equal full.log_history.last[:num_tokens], resumed.log_history.last[:num_tokens]
    end
  end

  def test_callbacks
    Dir.mktmpdir do |directory|
      recorder = Recorder.new
      trainer(max_steps: 3, logging_steps: 2, save_steps: 2, output_dir: directory, callbacks: [recorder]).train
      assert_equal [[:step, 1], [:step, 2], [:log, 2], [:save, 'checkpoint-2'], [:step, 3], [:log, 3]], recorder.events
    end
  end

  def test_print_callback
    output = StringIO.new
    trainer(max_steps: 1, callbacks: [PrintCallback.new(output)]).train
    assert_match(/\Aloss=\d.*step=1\n\z/, output.string)
  end

  def test_evaluation
    subject = trainer(max_steps: 2, eval_steps: 1, eval_dataset: ROWS.first(3))
    subject.train
    assert_equal(2, subject.log_history.count { |entry| entry.key?(:eval_loss) })
    before = snapshot(subject.model)
    first = subject.evaluate
    assert_equal before, snapshot(subject.model)
    assert_equal first, subject.evaluate
    assert subject.model.is_training
  end

  def test_evaluation_keeps_pending_training_metrics
    subject = trainer(max_steps: 2, logging_steps: 2, eval_steps: 1, eval_dataset: ROWS)
    subject.train
    training = subject.log_history.select { |entry| entry.key?(:loss) }
    assert_equal 1, training.length
    assert training.first.key?(:entropy)
  end

  def test_evaluate_restores_eval_mode
    subject = trainer
    subject.model.eval
    subject.evaluate(ROWS)
    refute subject.model.is_training
  end

  def test_evaluate_requires_data
    assert_raises(ConfigurationError) { trainer.evaluate }
  end

  def test_empty_dataset
    assert_raises(ConfigurationError) do
      SFTTrainer.new(model: tiny_model, tokenizer: tokenizer, train_dataset: [], args: SFTConfig.new)
    end
  end

  def test_schedules
    settings = { warmup_steps: 2, total_steps: 6 }
    values = ->(name) { (0..6).map { |step| Schedules.factor(name, step, **settings) } }
    assert_values [0.0, 0.5, 1.0, 0.75, 0.5, 0.25, 0.0], values.call(:linear)
    assert_values [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0], values.call(:constant_with_warmup)
    assert_values [1.0] * 7, values.call(:constant)
    assert_values [0.0, 0.5, 1.0, 0.853553, 0.5, 0.146447, 0.0], values.call(:cosine)
  end

  def test_config_errors
    assert_raises(ConfigurationError) { SFTConfig.new(learning_rte: 1) }
    assert_raises(ConfigurationError) { SFTConfig.new(max_steps: 0) }
    assert_raises(ConfigurationError) { SFTConfig.new(loss_type: :other) }
    assert_raises(ConfigurationError) { SFTConfig.new(lr_scheduler_type: 'other') }
    assert_raises(ConfigurationError) { SFTConfig.new(packing: true, max_length: nil) }
  end

  def test_config_round_trip
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'config.json')
      config = DPOConfig.new(beta: 0.3, loss_type: %w[sigmoid ipo], loss_weights: [1.0, 0.5])
      config.save(path)
      assert_equal config.to_h, DPOConfig.load(path).to_h
    end
  end
end
