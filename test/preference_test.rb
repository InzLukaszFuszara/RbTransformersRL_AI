# frozen_string_literal: true

require_relative 'test_helper'

class PreferenceTest < Minitest::Test
  include TestSupport

  PAIRS = [{ prompt: 'Niebo jest', chosen: ' niebieskie', rejected: ' zielone' },
           { prompt: '2+2=', chosen: '4', rejected: 'pięć' }].freeze

  def dpo(model: tiny_model, ref_model: nil, eval_dataset: nil, **options)
    args = DPOConfig.new(max_steps: 3, learning_rate: 1e-2, logging_steps: 1, **options)
    DPOTrainer.new(model: model, ref_model: ref_model, tokenizer: tokenizer, train_dataset: PAIRS,
                   eval_dataset: eval_dataset, args: args)
  end

  def test_preprocessing
    row = dpo.train_dataset[0]
    assert_equal(['Niebo jest', ' niebieskie<|endoftext|>', ' zielone<|endoftext|>'],
                 row.values_at(*DPOPreprocessor::COLUMNS).map do |ids|
                   tokenizer.decode(ids, skip_special_tokens: false)
                 end)
  end

  def test_implicit_prompt_from_messages
    question = { role: 'user', content: '?' }
    pair = { chosen: [question, { role: 'assistant', content: 'tak' }],
             rejected: [question, { role: 'assistant', content: 'nie' }] }
    row = DPOPreprocessor.new(tokenizer, DPOConfig.new).call(Dataset.new([pair]))[0]
    prompt = tokenizer.decode(row[:prompt_ids], skip_special_tokens: false)
    assert_equal "<|im_start|>user\n?<|im_end|>\n<|im_start|>assistant\n", prompt
    assert_equal "tak<|im_end|>\n", tokenizer.decode(row[:chosen_ids], skip_special_tokens: false)
  end

  def test_long_prompts_are_dropped
    dataset = DPOPreprocessor.new(tokenizer, DPOConfig.new(max_length: 6)).call(Dataset.new(PAIRS))
    assert_equal 1, dataset.size
  end

  def test_collator
    rows = [{ prompt_ids: [1, 2], chosen_ids: [3], rejected_ids: [4, 5], ref_chosen_logps: -1.0,
              ref_rejected_logps: -2.0 }]
    batch = DPOCollator.new(pad_token_id: 0).call(rows)
    assert_equal [[1, 2, 3, 0], [1, 2, 4, 5]], nested(batch[:input_ids])
    assert_equal [[0, 0, 1, 0], [0, 0, 1, 1]], nested(batch[:completion_mask])
    assert_equal [-1.0, -2.0], flat(batch[:ref_chosen_logps]) + flat(batch[:ref_rejected_logps])
    ends = DPOCollator.new(pad_token_id: 0, max_length: 2, truncation_mode: :keep_end).call(rows)
    assert_equal [[2, 3], [4, 5]], nested(ends[:input_ids])
  end

  def test_default_reference_starts_equal_to_the_model
    trainer = dpo
    trainer.train
    first = trainer.log_history.first
    assert_in_delta Math.log(2), first[:loss], 1e-5
    assert_in_delta 0.0, first[:'rewards/margins'], 1e-5
    assert_operator trainer.log_history.last[:'rewards/margins'], :>, 0
  end

  def test_precomputed_reference_gives_the_same_training
    trainers = [false, true].map { |flag| dpo(precompute_ref_log_probs: flag, eval_dataset: PAIRS) }
    trainers.each(&:train)
    assert_values snapshot(trainers[0].model), snapshot(trainers[1].model), 1e-4
    losses = trainers.flat_map { |trainer| [trainer.evaluate[:eval_loss], trainer.evaluate(PAIRS)[:eval_loss]] }
    losses.each { |loss| assert_in_delta losses.first, loss, 1e-4 }
  end

  def test_reference_does_not_change_unless_synchronized
    fixed = dpo
    before = snapshot(fixed.ref_model)
    fixed.train
    assert_equal before, snapshot(fixed.ref_model)
    synced = dpo(sync_ref_model: true, ref_model_mixup_alpha: 1.0, ref_model_sync_steps: 3)
    synced.train
    assert_equal snapshot(synced.model), snapshot(synced.ref_model)
  end

  def test_dropout_is_disabled
    models = [0.0, 0.5].map { |rate| tiny_model(residual_dropout: rate) }
    models.each { |model| dpo(model: model, eval_dataset: PAIRS, eval_steps: 1).train }
    assert_equal snapshot(models[0]), snapshot(models[1])
    active = tiny_model(residual_dropout: 0.5)
    dpo(model: active, disable_dropout: false).train
    refute_equal snapshot(models[0]), snapshot(active)
  end

  def test_same_model_as_reference
    model = tiny_model
    assert_raises(ConfigurationError) { dpo(model: model, ref_model: model) }
  end

  def test_dpo_config_errors
    [{ loss_type: :other }, { loss_type: [] }, { loss_type: %i[sigmoid ipo], loss_weights: [1.0] },
     { loss_type: :exo_pair }, { loss_type: :udpo, label_smoothing: 0.5 }, { ld_alpha: 1.5 },
     { loss_type: :bco_pair, f_divergence_type: :forward_kl }, { loss_type: :aot, use_weighting: true },
     { sync_ref_model: true, precompute_ref_log_probs: true }].each do |options|
      assert_raises(ConfigurationError, options.inspect) { DPOConfig.new(**options) }
    end
  end

  def test_reward_model_learns_the_preference
    model = Models::SequenceClassifier.from_causal_lm(tiny_model)
    args = RewardConfig.new(max_steps: 30, learning_rate: 1e-2)
    trainer = RewardTrainer.new(model: model, tokenizer: tokenizer, train_dataset: PAIRS, args: args)
    trainer.train
    assert_in_delta 1.0, trainer.log_history.last[:accuracy]
    assert_operator trainer.log_history.last[:margin], :>, 1.0
  end

  def test_reward_preprocessing_drops_long_pairs
    dataset = RewardPreprocessor.new(tokenizer, RewardConfig.new(max_length: 12)).call(Dataset.new(PAIRS))
    assert_equal 1, dataset.size
    assert_equal '2+2=4<|endoftext|>', tokenizer.decode(dataset[0][:chosen_ids], skip_special_tokens: false)
  end
end
