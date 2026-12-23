# frozen_string_literal: true

require_relative 'test_helper'

class ModelsTest < Minitest::Test
  include TestSupport

  def test_packed_sequences_do_not_see_each_other
    model = tiny_model
    packed = model.forward(T.tensor([[1, 2, 3, 4, 5]]), position_ids: T.tensor([[0, 1, 2, 0, 1]]))
    assert_values flat(model.forward(T.tensor([[4, 5]]))), packed.narrow(1, 3, 2)
  end

  def test_padding_does_not_change_results
    model = tiny_model
    padded = model.forward(T.tensor([[1, 2, 0, 0]]), attention_mask: T.tensor([[1, 1, 0, 0]]))
    assert_values flat(model.forward(T.tensor([[1, 2]]))), padded.narrow(1, 0, 2)
    refute flat(padded).any?(&:nan?)
  end

  def test_future_tokens_are_hidden
    model = tiny_model
    first = model.forward(T.tensor([[1, 2, 3]])).narrow(1, 0, 2)
    assert_values flat(first), model.forward(T.tensor([[1, 2, 9]])).narrow(1, 0, 2)
  end

  def test_tied_embeddings
    tied = tiny_model(tie_word_embeddings: true)
    assert_equal [1, 2, tokenizer.vocab_size], tied.forward(T.tensor([[1, 2]])).sizes
    refute_includes Models.named(tied).keys, 'lm_head.weight'
  end

  def test_save_and_load
    model = tiny_model
    Dir.mktmpdir do |directory|
      model.save_pretrained(directory)
      loaded = Models::CausalLM.from_pretrained(directory)
      assert_equal snapshot(model), snapshot(loaded)
      assert_equal model.config.to_h, loaded.config.to_h
    end
  end

  def test_reference_model_is_independent
    model = tiny_model
    reference = Models.create_reference_model(model)
    before = snapshot(reference)
    T::NoGradGuard.new { model.parameters.each { |parameter| parameter.add_(1.0) } }
    assert_equal before, snapshot(reference)
    refute reference.is_training
    refute reference.parameters.any?(&:requires_grad)
  end

  # Metodę wywołuje rbtorchrl_ai, gdy tworzy sieć docelową.
  def test_deep_copy_is_independent
    [tiny_model, Models::SequenceClassifier.from_causal_lm(tiny_model)].each do |model|
      model.eval
      model.parameters.first.requires_grad_(false)
      model.gradient_checkpointing_enable
      copy = model.deep_copy
      before = snapshot(model)
      assert_instance_of model.class, copy
      assert_equal before, snapshot(copy)
      assert_equal model.parameters.map(&:requires_grad), copy.parameters.map(&:requires_grad)
      refute copy.is_training
      T::NoGradGuard.new { model.parameters.each { |parameter| parameter.add_(1.0) } }
      assert_equal before, snapshot(copy)
    end
  end

  def test_copy_parameters_mixes_weights
    source = tiny_model(seed: 1)
    target = tiny_model(seed: 2)
    expected = snapshot(source).flatten.zip(snapshot(target).flatten).map { |a, b| (0.25 * a) + (0.75 * b) }
    Models.copy_parameters(source, target, weight: 0.25)
    assert_values expected, snapshot(target)
  end

  def test_copy_parameters_rejects_other_architectures
    assert_raises(ArgumentError) { Models.copy_parameters(tiny_model, tiny_model(num_hidden_layers: 2)) }
  end

  def test_classifier_reads_last_token
    model = Models::SequenceClassifier.from_causal_lm(tiny_model)
    single = model.forward(T.tensor([[1, 2]]))
    padded = model.forward(T.tensor([[1, 2, 0], [1, 2, 3]]), attention_mask: T.tensor([[1, 1, 0], [1, 1, 1]]))
    assert_values flat(single), padded.narrow(0, 0, 1)
  end

  def test_generate_stops_at_eos
    model = tiny_model
    tokens = model.generate([1, 2], max_new_tokens: 5)
    assert_equal 5, tokens.length
    assert_equal tokens.first(1), model.generate([1, 2], max_new_tokens: 5, eos_token_id: tokens.first)
    sampled = Array.new(2) { model.generate([1], max_new_tokens: 5, temperature: 1.0, generator: T::Generator.new(7)) }
    assert_equal sampled[0], sampled[1]
    assert_raises(ArgumentError) { model.generate([], max_new_tokens: 1) }
  end

  def test_config_validation
    assert_raises(ConfigurationError) { Models::TransformerConfig.new }
    assert_raises(ConfigurationError) { Models::TransformerConfig.new(vocab_size: 5, hidden_size: 10) }
    assert_raises(ConfigurationError) { Models::TransformerConfig.new(vocab_size: 5, num_key_value_heads: 3) }
  end
end
