# frozen_string_literal: true

require_relative 'test_helper'

class CallbacksTest < Minitest::Test
  include TestSupport

  def train(callback, directory, model: tiny_model, **options)
    args = SFTConfig.new(output_dir: directory, max_steps: 4, learning_rate: 1e-2, **options)
    trainer = SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: [{ text: 'ala ma kota' }], args: args,
                             callbacks: [callback])
    trainer.train
    trainer
  end

  def weights(directory) = snapshot(Models::CausalLM.from_pretrained(directory))

  def between(first, second, weight)
    first.zip(second).map { |left, right| left.zip(right).map { |a, b| a + (weight * (b - a)) } }
  end

  def test_order_of_events
    events = []
    callback = Class.new(Callback) do
      %i[on_train_begin on_step_end on_log on_save on_train_end].each do |name|
        define_method(name) { |*| events << name }
      end
    end
    Dir.mktmpdir { |directory| train(callback.new, directory, max_steps: 1, save_steps: 1, logging_steps: 2) }
    assert_equal %i[on_train_begin on_step_end on_save on_log on_train_end], events
  end

  # Wartości porównuje z TRL ExperimentalParityTest.
  def test_bema_before_update_after_keeps_initial_weights
    Dir.mktmpdir do |directory|
      callback = BEMACallback.new(update_after: 10)
      train(callback, directory)
      assert_equal snapshot(tiny_model), snapshot(callback.running_model)
      assert_equal snapshot(tiny_model), weights(File.join(directory, 'bema'))
    end
    assert_raises(ConfigurationError) { BEMACallback.new(update_frequency: 1) }
  end

  def test_merge_after_training
    Dir.mktmpdir do |directory|
      target = tiny_model(seed: 3)
      trained = train(MergeModelCallback.new(target: target, weight: 0.25), directory)
      assert_equal %w[checkpoint-4], Dir.children(directory)
      assert_values between(snapshot(trained.model), snapshot(target), 0.25),
                    weights(File.join(directory, 'checkpoint-4', 'merged'))
    end
  end

  def test_merge_at_every_checkpoint_with_a_saved_model
    Dir.mktmpdir do |directory|
      target = File.join(directory, 'target')
      tiny_model(seed: 3).save_pretrained(target)
      train(MergeModelCallback.new(target: target, method: :slerp, merge_at_every_checkpoint: true), directory,
            save_steps: 2)
      merged = Dir.glob(File.join(directory, 'checkpoint-*', 'merged')).map { |path| weights(path) }
      assert_equal 2, merged.length
      refute_equal(*merged)
    end
  end

  def test_slerp
    first, second = [0, 3].map { |seed| tiny_model(seed: seed) }
    ends = [0.0, 1.0].map { |weight| snapshot(Models.merge(first, second, weight: weight, method: :slerp)) }
    [first, second].zip(ends) { |model, merged| assert_values snapshot(model), merged }
    # Dwa prostopadłe wektory w połowie łuku.
    middle = Models.send(:slerp, T.tensor([1.0, 0.0]), T.tensor([0.0, 1.0]), 0.5)
    assert_values [Math.sqrt(0.5)] * 2, middle
    assert_values [1.5, 3.0], Models.send(:slerp, T.tensor([1.0, 2.0]), T.tensor([2.0, 4.0]), 0.5)
  end

  def test_merge_errors
    model = tiny_model
    assert_raises(ArgumentError) { Models.merge(model, tiny_model, method: :ties) }
    assert_raises(ArgumentError) { Models.merge(model, tiny_model, weight: 2) }
    %i[linear slerp].each do |method|
      assert_raises(ArgumentError) { Models.merge(model, tiny_model(num_hidden_layers: 2), method: method) }
    end
  end
end
