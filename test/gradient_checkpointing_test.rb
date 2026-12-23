# frozen_string_literal: true

require_relative 'test_helper'

class GradientCheckpointingTest < Minitest::Test
  include TestSupport

  INPUT = [[1, 2, 3, 4], [5, 6, 0, 0]].freeze
  MASK = [[1, 1, 1, 1], [1, 1, 0, 0]].freeze

  def test_gradients_are_the_same
    { plain: {}, dropout: { residual_dropout: 0.3, attention_dropout: 0.2 }, qwen3: { model_type: 'qwen3' } }
      .each_value do |options|
      model = tiny_model(num_hidden_layers: 3, **options)
      expected = gradients(model)
      model.gradient_checkpointing_enable
      calls = count_layer_calls { assert_equal expected, gradients(model) }
      assert_equal 6, calls
      model.gradient_checkpointing_disable
      assert_equal(3, count_layer_calls { gradients(model) })
    end
  end

  def test_dropout_after_backward_continues_the_random_stream
    model = tiny_model(residual_dropout: 0.3)
    expected = [gradients(model), flat(T.rand([3]))]
    model.gradient_checkpointing_enable
    assert_equal expected, [gradients(model), flat(T.rand([3]))]
  end

  def test_frozen_embeddings
    model = tiny_model(num_hidden_layers: 2)
    Models.named(model)['model.embed_tokens.weight'].requires_grad_(false)
    expected = gradients(model)
    model.gradient_checkpointing_enable
    assert_equal expected, gradients(model)
  end

  def test_evaluation_runs_layers_once
    model = tiny_model
    model.gradient_checkpointing_enable
    calls = count_layer_calls do
      T::NoGradGuard.new { model.forward(T.tensor(INPUT)) }
      model.eval
      model.forward(T.tensor(INPUT)).sum.backward
    end
    assert_equal 2, calls
  end

  def test_training_gives_the_same_weights
    %i[float32 bfloat16].each do |type|
      weights = [false, true].map do |enabled|
        model = tiny_model.tap { |created| created.to(type) }
        args = SFTConfig.new(max_steps: 3, learning_rate: 1e-2, gradient_checkpointing: enabled)
        trainer = SFTTrainer.new(model: model, tokenizer: tokenizer, args: args,
                                 train_dataset: [{ text: 'Ala ma kota' }])
        assert_predicate trainer.train.training_loss, :finite?
        assert_equal [type], model.parameters.map(&:dtype).uniq
        assert_operator trainer.log_history.last[:grad_norm], :>, 0
        snapshot(model)
      end
      assert_equal(*weights)
    end
  end

  private

  def gradients(model)
    model.train
    model.zero_grad
    T.manual_seed(3)
    model.forward(T.tensor(INPUT), attention_mask: T.tensor(MASK)).square.mean.backward
    Models.named(model).select { |_, weight| weight.requires_grad }.transform_values { |weight| flat(weight.grad) }
  end

  def count_layer_calls(&)
    calls = 0
    trace = TracePoint.new(:call) do |point|
      calls += 1 if point.method_id == :forward && point.self.is_a?(Models::DecoderLayer)
    end
    trace.enable(&)
    calls
  end
end
