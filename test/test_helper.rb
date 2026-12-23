# frozen_string_literal: true

$LOAD_PATH.unshift File.expand_path('../lib', __dir__)
require 'minitest/autorun'
require 'tmpdir'
require 'rbtransformersrl_ai'

# Małe modele i porównania tensorów dla testów.
module TestSupport
  include RbTransformersRLAI

  T = RbTorchAI

  def tokenizer
    @tokenizer ||= Tokenization::ByteTokenizer.new
  end

  def tiny_model(seed: 0, **options)
    T.manual_seed(seed)
    defaults = { vocab_size: tokenizer.vocab_size, hidden_size: 16, num_hidden_layers: 1, num_attention_heads: 2 }
    Models::CausalLM.new(Models::TransformerConfig.new(**defaults, **options))
  end

  def flat(tensor)
    TensorUtils.to_flat_a(tensor)
  end

  # Tensor jako zagnieżdżona tablica.
  def nested(tensor)
    tensor.sizes.drop(1).reverse.reduce(flat(tensor)) { |values, size| values.each_slice(size).to_a }
  end

  def snapshot(model)
    model.parameters.map { |parameter| flat(parameter) }
  end

  def assert_values(expected, actual, delta = 1e-5)
    expected = Array(expected).flatten
    actual = actual.is_a?(T::Tensor) ? flat(actual) : Array(actual).flatten
    assert_equal expected.length, actual.length
    expected.zip(actual).each { |left, right| assert_in_delta left, right, delta }
  end
end
