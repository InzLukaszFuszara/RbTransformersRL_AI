# frozen_string_literal: true

require_relative 'test_helper'
require 'minitest/mock'

# Porównuje MathAnswer z biblioteką math-verify, której wyniki zapisał tools/math_reference.py.
class MathAnswerTest < Minitest::Test
  include RbTransformersRLAI

  REFERENCE = JSON.parse(File.read(File.expand_path('fixtures/math_answers.json', __dir__)), symbolize_names: true)
  # Zapisy, które math-verify ocenia inaczej, choć znaczą to samo.
  EQUAL_ONLY_HERE = ['\text{17}', '\pi(r)^2', '\frac{1\pm\sqrt{5}}{2}'].freeze
  # math-verify uznaje 2<x<3 także za zbiór złożony z końców przedziału.
  ENDPOINTS = '2<x<3'
  # Tych działań gem nie liczy, więc nie przyznaje za nie nagrody.
  UNSUPPORTED = /\\int|\\sum|\\lim|\\frac\{d\}/

  def grade(solution, answer)
    gold = MathAnswer.parse_solution(solution)
    MathAnswer.equal?(gold, MathAnswer.parse_answer(answer)) if gold
  end

  def test_pairs
    REFERENCE[:pairs].each do |solution, answer, reward|
      expected = reward&.positive?
      expected = false if solution.match?(UNSUPPORTED)
      expected = true if solution == '$\log(x^2)$'
      assert_equal [solution, answer, expected], [solution, answer, grade(solution, answer)]
    end
  end

  REFERENCE[:groups].each_with_index do |group, number|
    define_method(:"test_group_#{number}") do
      group[:expressions].each_with_index do |gold, row|
        group[:expressions].each_with_index do |answer, column|
          expected = group[:equal][row][column] == '1'
          actual = grade("$#{gold}$", "\\boxed{#{answer}}")
          next if expected == actual || (actual && EQUAL_ONLY_HERE.intersect?([gold, answer]))
          next if expected && gold == ENDPOINTS

          assert_equal [gold, answer, expected], [gold, answer, actual]
        end
      end
    end
  end

  def test_infinite_ends
    refute grade('$(2,3)$', '\boxed{(2,\infty)}')
    refute grade('$\infty$', '\boxed{5}')
    assert grade('$x<0$', '\boxed{(-\infty,0)}')
  end

  # Liczba z niezrozumianego zapisu nie może zostać wynikiem.
  def test_unsupported_notation
    refute grade('$\sum_{k=1}^{3} k$', '\boxed{1}')
    assert grade('$\sum_{k=1}^{3} k$', '\boxed{\sum_{k=1}^{3} k}')
  end

  def test_hostile_answers
    ['5^{5^{5^{5^5}}}', '(' * 50_000, '-' * 20_000, "#{'1+' * 20_000}1", '\frac{1}{' * 3000, '999!!!', '10^{100000000}',
     '\boxed{' * 3000, '+', '\frac', '0\infty', 'x_', '\begin{pmatrix}1', 'é'].each do |text|
      refute grade('$7$', "\\boxed{#{text}}"), text[0, 20]
    end
  end

  def test_slow_patterns_are_stopped
    with_timeout(0.2) do
      slow = MathAnswer::Patterns.send(:compile, '\A(?<expr>(a|a)+)\k<expr>\z')
      MathAnswer::Patterns.stub(:answer, [[0, slow, :plain]]) do
        assert_nil MathAnswer::Extractor.new(solution: false).call("#{'a' * 60}b")
      end
    end
  end

  def test_rewards
    messages = ['', '</think>\boxed{5}', '</think>\boxed{4}'].map do |text|
      [{ role: 'assistant', content: "\\boxed{4}#{text}" }]
    end
    assert_equal REFERENCE[:reasoning], Rewards.reasoning_accuracy_reward(completions: messages, solution: %w[4 4 4])
    assert_equal [1.0, 0.0, nil], Rewards.accuracy_reward(completions: ['\boxed{4}', 'brak', '\boxed{4}'],
                                                          solution: %w[4 4 nic])
  end

  def test_cosine_scaled_reward
    reward = Rewards.get_cosine_scaled_reward(max_len: 10)
    cases = %w[4 5].product([1, 5, 10, 30])
    actual = reward.call(completions: cases.map { |answer, _| "\\boxed{#{answer}}" }, solution: ['4'] * cases.length,
                         completion_ids: cases.map { |_, length| [1] * length })
    REFERENCE[:cosine].zip(actual) { |expected, value| assert_in_delta expected, value, 1e-9 }
    assert_equal [nil], reward.call(completions: ['\boxed{4}'], solution: ['nic'], completion_ids: [[1]])
  end

  private

  def with_timeout(seconds)
    patterns = MathAnswer::Patterns
    original = patterns.send(:remove_const, :TIMEOUT)
    patterns.const_set(:TIMEOUT, seconds)
    yield
  ensure
    patterns.send(:remove_const, :TIMEOUT)
    patterns.const_set(:TIMEOUT, original)
  end
end
