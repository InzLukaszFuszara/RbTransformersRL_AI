# frozen_string_literal: true

require_relative 'test_helper'

class LoraTest < Minitest::Test
  include TestSupport

  TEXTS = %w[ala kot pies dom].map { |text| { text: text } }.freeze
  PAIRS = [{ prompt: 'Niebo jest', chosen: ' niebieskie', rejected: ' zielone' },
           { prompt: '2+2=', chosen: '4', rejected: 'pięć' }].freeze
  IDS = [[1, 2, 3, 4]].freeze

  def lora(**options) = LoraConfig.new(r: 4, **options)
  def logits(model) = flat(model.forward(T.tensor(IDS)))

  def sft(model: tiny_model, peft_config: lora, **options)
    args = SFTConfig.new(learning_rate: 1e-2, per_device_train_batch_size: 2, logging_steps: 1, **options)
    SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: TEXTS, args: args, peft_config: peft_config)
  end

  def dpo(model:, peft_config: nil, ref_model: nil, **options)
    args = DPOConfig.new(max_steps: 3, learning_rate: 1e-2, logging_steps: 1, **options)
    DPOTrainer.new(model: model, ref_model: ref_model, tokenizer: tokenizer, train_dataset: PAIRS, args: args,
                   peft_config: peft_config)
  end

  # Model z adapterem, który zmienia wynik.
  def adapted_model
    model = tiny_model
    sft(model: model, max_steps: 2).train
    model
  end

  def base_weights(model)
    Models.named(model).reject { |name, _| name.include?('adapter_') }.transform_values { |tensor| flat(tensor) }
  end

  def test_new_adapter_changes_nothing
    model = tiny_model
    before = logits(model)
    model.add_adapter(lora)
    assert_equal before, logits(model)
    trainable = Models.named(model).select { |_, tensor| tensor.requires_grad }
    assert_equal 4, trainable.length
    assert(trainable.each_key.all? { |name| name.include?('adapter_') })
  end

  def test_training_changes_only_the_adapter
    model = tiny_model
    before = logits(model)
    weights = base_weights(model)
    trainer = sft(model: model, num_train_epochs: 5)
    trainer.train
    assert_operator trainer.log_history.last[:loss], :<, trainer.log_history.first[:loss]
    assert_equal weights, base_weights(model)
    refute_equal before, logits(model)
    assert_equal(before, model.without_adapter { logits(model) })
    assert_equal 'default', model.active_adapter
  end

  def test_adapter_is_restored_after_an_error
    model = adapted_model
    assert_raises(RuntimeError) { model.without_adapter { raise 'błąd' } }
    assert_equal 'default', model.active_adapter
  end

  def test_merge
    model = adapted_model
    expected = logits(model)
    names = Models.named(tiny_model).keys
    model.merge_adapter
    assert_values expected, logits(model), 1e-5
    assert_equal names, Models.named(model).keys
    assert model.parameters.all?(&:requires_grad)
    refute_predicate model, :adapters?
    model.add_adapter(lora)
    assert_values expected, logits(model), 1e-5
  end

  def test_save_and_load
    Dir.mktmpdir do |directory|
      model = adapted_model
      model.save_pretrained(directory)
      assert_equal %w[adapter_config.json adapter_model.safetensors], Dir.children(directory).sort
      loaded = tiny_model.load_adapter(directory)
      assert_equal logits(model), logits(loaded)
      assert(loaded.parameters.none?(&:requires_grad))
      error = assert_raises(ArgumentError) { tiny_model(num_hidden_layers: 2).load_adapter(directory) }
      assert_match(/layers\.1/, error.message)
    end
  end

  def test_full_layer_training
    T.manual_seed(1)
    model = Models::SequenceClassifier.new(tiny_model.config)
    head = flat(Models.named(model)['score.weight'])
    trainer = RewardTrainer.new(model: model, tokenizer: tokenizer, train_dataset: PAIRS,
                                args: RewardConfig.new(max_steps: 2, learning_rate: 1e-2),
                                peft_config: lora(task_type: 'SEQ_CLS'))
    trainer.train
    expected = logits(model)
    assert_equal head, flat(Models.named(model)['score.weight'])
    model.merge_adapter
    refute_equal head, flat(Models.named(model)['score.weight'])
    assert_values expected, logits(model), 1e-5
  end

  def test_bias_of_fully_trained_layer
    model = tiny_model(model_type: 'qwen2')
    sft(model: model, peft_config: lora(target_modules: %w[v_proj], modules_to_save: %w[q_proj]), max_steps: 2).train
    expected = logits(model)
    assert_values expected, logits(model.merge_adapter), 1e-5
  end

  def test_half_precision_base_trains_float32_adapter
    model = tiny_model
    model.to(:bfloat16)
    trainer = sft(model: model, max_steps: 2)
    trainer.train
    types = Models.named(model).group_by { |name, _| name.include?('adapter_') }
    assert_equal([:float32], types[true].map { |_, tensor| tensor.scalar_type }.uniq)
    assert_equal([:bfloat16], types[false].map { |_, tensor| tensor.scalar_type }.uniq)
    assert_equal :bfloat16, model.merge_adapter.parameters.first.scalar_type
  end

  def test_dropout_works_only_in_training
    model = tiny_model.add_adapter(lora(lora_dropout: 0.5))
    T::NoGradGuard.new { model.parameters.select(&:requires_grad).each { |tensor| tensor.fill_(0.5) } }
    model.train
    refute_equal logits(model), logits(model)
    model.eval
    assert_equal logits(model), logits(model)
  end

  def test_gradient_checkpointing_gives_the_same_training
    models = [false, true].map do |flag|
      model = tiny_model(num_hidden_layers: 2)
      T.manual_seed(3)
      sft(model: model, max_steps: 3, gradient_checkpointing: flag).train
      snapshot(model)
    end
    assert_values(*models)
  end

  def test_resume_matches_uninterrupted_training
    Dir.mktmpdir do |directory|
      full = sft(num_train_epochs: 3, save_steps: 3, output_dir: directory)
      full.train
      checkpoint = File.join(directory, 'checkpoint-3')
      refute_path_exists File.join(checkpoint, 'weights.pt')
      resumed = sft(num_train_epochs: 3)
      resumed.train(resume_from_checkpoint: checkpoint)
      assert_values snapshot(full.model), snapshot(resumed.model)
    end
  end

  def test_new_adapter_is_compared_with_the_base_model
    model = tiny_model
    before = logits(model)
    trainer = dpo(model: model, peft_config: lora)
    trainer.train
    assert_equal before, flat(trainer.ref_model.forward(T.tensor(IDS)))
    refute_equal before, logits(model)
    assert_operator trainer.log_history.last[:'rewards/margins'], :>, 0
  end

  def test_existing_adapter_is_compared_with_its_copy
    model = adapted_model
    before = logits(model)
    trainer = nil
    Dir.mktmpdir do |directory|
      trainer = dpo(model: model, save_steps: 1, output_dir: directory)
      trainer.train
      assert_path_exists File.join(directory, 'checkpoint-3', 'ref', 'adapter_model.safetensors')
      resumed = dpo(model: adapted_model)
      resumed.train(resume_from_checkpoint: File.join(directory, 'checkpoint-1'))
      assert_values snapshot(model), snapshot(resumed.model)
    end
    assert_equal before, flat(trainer.ref_model.forward(T.tensor(IDS)))
    refute_equal before, logits(model)
  end

  def test_separate_reference_model
    reference = tiny_model(seed: 7)
    trainer = dpo(model: tiny_model, ref_model: reference, peft_config: lora)
    trainer.train
    assert_same reference, trainer.ref_model
  end

  def test_trainer_errors
    assert_raises(ConfigurationError) { sft(model: adapted_model) }
    assert_raises(ConfigurationError) { dpo(model: tiny_model, peft_config: lora, sync_ref_model: true) }
    assert_raises(ConfigurationError) { Models::SequenceClassifier.from_causal_lm(adapted_model) }
    assert_raises(ConfigurationError) { sft(peft_config: lora(target_modules: %w[query])) }
    assert_raises(ConfigurationError) { sft(peft_config: lora(modules_to_save: %w[embed_tokens])) }
  end

  def test_model_errors
    model = adapted_model
    assert_raises(ConfigurationError) { model.add_adapter(lora) }
    assert_raises(ConfigurationError) { model.with_adapter('inny') { nil } }
    assert_raises(ConfigurationError) { model.save_adapter('x', name: 'inny') }
    assert_raises(ConfigurationError) { tiny_model.merge_adapter }
  end

  def test_config_errors
    [{ r: 0 }, { lora_alpha: 0 }, { lora_dropout: 1.0 }, { target_modules: [] }, { target_modules: nil },
     { task_type: 'SEQ_2_SEQ_LM' }].each do |options|
      assert_raises(ConfigurationError, options.inspect) { LoraConfig.new(**options) }
    end
  end

  def test_config_file
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'adapter_config.json')
      LoraConfig.new(r: 2, use_rslora: true, lora_alpha: 4).save(path)
      assert_in_delta 4 / Math.sqrt(2), LoraConfig.load(path).scaling
      [{ peft_type: 'IA3' }, { peft_type: 'LORA', use_dora: true }, { peft_type: 'LORA', bias: 'all' },
       { peft_type: 'LORA', rank_pattern: { q_proj: 2 } }].each do |values|
        File.write(path, JSON.generate(values))
        assert_raises(ConfigurationError, values.inspect) { LoraConfig.load(path) }
      end
    end
  end
end
