# frozen_string_literal: true

require_relative 'test_helper'
require_relative 'parity_support'

# Porównuje gem z wynikami oryginalnego TRL zapisanymi przez tools/trl_reference.py.
class TrlParityTest < Minitest::Test
  include ParitySupport

  LENGTH_REWARD = ->(completion_ids:) { completion_ids.map { |ids| ids.length / 2.0 } }
  REMAINDER_REWARD = lambda do |completion_ids:|
    completion_ids.map(&:sum).map { |sum| (sum % 5).zero? ? nil : (sum % 7) / 3.0 }
  end

  def test_reference_version
    assert_equal TRL_VERSION, REFERENCE[:versions][:trl]
  end

  def test_model_forward
    forward = REFERENCE[:forward]
    ids, mask = forward.values_at(:input_ids, :attention_mask).map { |values| T.tensor(values) }
    # Pozycje uzupełnienia nie wpływają na trening, więc porównujemy tylko tokeny.
    logits = nested(policy.forward(ids, attention_mask: mask))
    assert_values forward[:logits][0], logits[0]
    assert_values forward[:logits][1].first(3), logits[1].first(3)
    assert_values forward[:rewards], classifier.forward(ids, attention_mask: mask)
  end

  REFERENCE[:sft].each do |name, expected|
    define_method(:"test_sft_#{name}") do
      rows = REFERENCE[name == :completion ? :completions : :texts]
      trainer = SFTTrainer.new(**common(policy, rows), args: SFTConfig.new(**options(expected)))
      check(expected, trainer, watched: 'lm_head.weight')
    end
  end

  REFERENCE[:dpo].each do |name, expected|
    define_method(:"test_dpo_#{name}") do
      trainer = DPOTrainer.new(**common(policy, REFERENCE[:pairs]), ref_model: reference,
                                                                    args: DPOConfig.new(**options(expected)))
      check(expected, trainer)
    end
  end

  REFERENCE[:reward].each do |name, expected|
    define_method(:"test_reward_#{name}") do
      rows = REFERENCE[:pairs].map { |row| name == :margin ? row.merge(margin: 0.5) : row }
      trainer = RewardTrainer.new(**common(classifier, rows), args: RewardConfig.new(**options(expected)))
      check(expected, trainer, watched: 'score.weight')
    end
  end

  REFERENCE[:grpo][:cases].each do |name, expected|
    define_method(:"test_grpo_#{name}") { check_rollouts(GRPOTrainer, GRPOConfig, expected) }
  end

  REFERENCE[:rloo].each do |name, expected|
    define_method(:"test_rloo_#{name}") { check_rollouts(RLOOTrainer, RLOOConfig, expected) }
  end

  REFERENCE[:kto].each do |name, expected|
    define_method(:"test_kto_#{name}") do
      args = KTOConfig.new(shuffle_dataset: false, **options(expected))
      trainer = nil
      capture_io { trainer = KTOTrainer.new(**common(policy, expected[:rows]), ref_model: reference, args: args) }
      check(expected, trainer)
    end
  end

  REFERENCE[:sampling][:cases].each_with_index do |expected, index|
    define_method(:"test_sampling_filter_#{index}") do
      sampling = Models::Sampling.new(**expected[:options])
      logits, ids = REFERENCE[:sampling].values_at(:logits, :ids)
      seen = ids.map { |row| logits.first.each_index.map { |token| row.include?(token) } }
      filtered = sampling.filter(T.tensor(logits), T.tensor(seen))
      expected[:logits].zip(nested(filtered)) do |wanted, actual|
        assert_equal(wanted.map(&:nil?), actual.map { |value| value == -Float::INFINITY })
        assert_values wanted.compact, actual.reject(&:infinite?)
      end
    end
  end

  def test_rewards
    expected = REFERENCE[:rewards]
    texts, completion_ids = expected.values_at(:texts, :ids)
    messages = texts.map { |text| [{ role: 'assistant', content: text }] }
    [texts, messages].each do |completions|
      assert_equal expected[:think_format], Rewards.think_format_reward(completions: completions)
    end
    repetition = Rewards.get_repetition_penalty_reward(ngram_size: 2, max_penalty: -0.5)
    overlong = Rewards.get_soft_overlong_punishment(max_completion_len: 10, soft_punish_cache: 4)
    assert_values expected[:repetition], repetition.call(completion_ids: completion_ids)
    assert_values expected[:overlong], overlong.call(completion_ids: completion_ids)
  end

  def test_greedy_generation
    prompts, completions = REFERENCE[:greedy].values_at(:prompts, :completions)
    assert_equal completions, policy.generate_batch(prompts, max_new_tokens: completions.first.length)
    assert_equal REFERENCE[:greedy][:penalized],
                 policy.generate(prompts.last, max_new_tokens: completions.first.length, repetition_penalty: 1.3)
  end

  REFERENCE[:packing][:packed].each do |strategy, expected|
    define_method(:"test_packing_#{strategy}") do
      dataset = Dataset.new(REFERENCE[:packing][:rows])
      packed = Packing.pack_dataset(dataset, REFERENCE[:packing][:seq_length], strategy: strategy)
      assert_equal expected, packed.to_a
    end
  end

  def test_extract_prompt
    REFERENCE[:extract_prompt].each do |row|
      assert_equal row[:result], DataUtils.extract_prompt(row[:example])
    end
  end

  private

  def check_rollouts(trainer, config, expected)
    args = config.new(per_device_train_batch_size: 6, num_generations: 3, max_completion_length: 7,
                      shuffle_dataset: false, **options(expected))
    options = { args: args, reward_funcs: { length_reward: LENGTH_REWARD, remainder_reward: REMAINDER_REWARD },
                rollout_func: rollout(REFERENCE[:grpo][:completions].each) }
    options[:ref_model] = reference unless args.beta.zero?
    check(expected, trainer.new(**common(policy, REFERENCE[:grpo][:prompts]), **options))
  end

  # Odtwarza odpowiedzi, na których trenował oryginał.
  def rollout(generated)
    lambda do |prompts, trainer|
      { prompt_ids: prompts.map { |prompt| trainer.tokenizer.encode(prompt).ids }, completion_ids: generated.next }
    end
  end
end
