# frozen_string_literal: true

require_relative 'test_helper'

class TensorUtilsTest < Minitest::Test
  include TestSupport

  def test_pad
    assert_equal [[1, 2, 3], [4, 5, 0]], nested(TensorUtils.pad([[1, 2, 3], [4, 5]]))
    assert_equal [[9, 1]], nested(TensorUtils.pad([[1]], padding_value: 9, padding_side: :left, pad_to_multiple_of: 2))
    assert_raises(ArgumentError) { TensorUtils.pad([[1]], padding_side: :up) }
  end

  def test_log_probabilities_and_entropy
    logits = T.tensor([[0.0, 0.0], [0.0, 1000.0]])
    assert_values [Math.log(0.5), 0.0], TensorUtils.selective_log_softmax(logits, T.tensor([0, 1]))
    assert_values [Math.log(2), 0.0], TensorUtils.entropy_from_logits(logits)
  end

  def test_masked_mean_of_nothing
    assert_in_delta 0.0, TensorUtils.masked_mean(T.ones([2]), T.zeros([2]))
  end

  def test_token_scores_ignore_masked_labels
    logits = T.zeros([1, 3, 4])
    scores = TokenScores.new(logits, T.tensor([[1, 2, -100]]))
    assert_values [-Math.log(4), 0.0], scores.log_probs
    assert_values [Math.log(4), 0.0], scores.entropy
    assert_values [-Math.log(4), 0.0], scores.log_sum_sq_probs
    assert_values [1.0, 0.0], scores.mask
  end
end
