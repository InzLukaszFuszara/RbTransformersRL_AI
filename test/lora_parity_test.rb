# frozen_string_literal: true

require_relative 'test_helper'
require 'tokenizers'

# Porównuje trening LoRA z oryginalnymi TRL i PEFT. Adaptery i wyniki zapisał tools/lora_reference.py.
class LoraParityTest < Minitest::Test
  include TestSupport

  FIXTURES = File.expand_path('fixtures', __dir__)
  REFERENCE = JSON.parse(File.read(File.join(FIXTURES, 'lora/lora_reference.json')), symbolize_names: true)
  MODELS = JSON.parse(File.read(File.join(FIXTURES, 'trl_reference.json')), symbolize_names: true)
  REWARDS = {
    length_reward: ->(completion_ids:) { completion_ids.map { |ids| ids.length / 2.0 } },
    remainder_reward: lambda do |completion_ids:|
      completion_ids.map(&:sum).map { |sum| (sum % 5).zero? ? nil : (sum % 7) / 3.0 }
    end
  }.freeze

  REFERENCE[:cases].each do |name, expected|
    define_method(:"test_#{name}") do
      trainer = build(name, expected)
      trainer.train
      compare_logs(expected[:logs], trainer.log_history)
      compare_adapters(directory(name, 'trained'), trainer.model)
      logits = trainer.model.forward(T.tensor(REFERENCE[:input_ids]))
      assert_values expected[:logits], logits, 1e-2
      trainer.model.eval
      merged = trainer.model.merge_adapter.forward(T.tensor(REFERENCE[:input_ids]))
      assert_values flat(logits), merged, 1e-4
    end
  end

  private

  def directory(name, stage)
    File.join(FIXTURES, 'lora', name.to_s, stage)
  end

  def build(name, expected)
    model = base_model(expected[:trainer])
    kind = expected[:trainer]
    options = { model: model, tokenizer: tokenizer, train_dataset: expected[:rows], args: arguments(kind, expected) }
    options.merge!(rollouts) if %w[GRPO RLOO].include?(kind)
    initial = directory(name, 'initial')
    if expected[:trained]
      model.load_adapter(initial, trainable: true)
      return quiet { trainer_class(kind).new(**options) }
    end
    trainer = quiet { trainer_class(kind).new(**options, peft_config: LoraConfig.new(**expected[:lora])) }
    model.load_adapter_weights(initial)
    trainer
  end

  def quiet
    result = nil
    capture_io { result = yield }
    result
  end

  def trainer_class(kind) = RbTransformersRLAI.const_get("#{kind}Trainer")

  def arguments(kind, expected)
    shuffle = %w[KTO GRPO RLOO].include?(kind) ? { shuffle_dataset: false } : {}
    RbTransformersRLAI.const_get("#{kind}Config").new(logging_steps: 1, max_steps: 3, learning_rate: 1e-2,
                                                      warmup_steps: 1, **shuffle, **expected[:options])
  end

  def rollouts
    generated = MODELS[:grpo][:completions].each
    { reward_funcs: REWARDS, rollout_func: lambda do |prompts, trainer|
      { prompt_ids: prompts.map { |prompt| trainer.tokenizer.encode(prompt).ids }, completion_ids: generated.next }
    end }
  end

  def compare_logs(expected, actual)
    assert_equal expected.length, actual.length
    expected.zip(actual) do |log, entry|
      log.except(:step).each do |name, value|
        assert_in_delta value, entry.fetch(name), [value.abs * 1e-3, 1e-4].max, name
      end
    end
  end

  # Zapis gema ma te same nazwy i wartości co zapis PEFT.
  def compare_adapters(expected, model)
    Dir.mktmpdir do |saved|
      model.save_adapter(saved)
      wanted, actual = [expected, saved].map { |path| Safetensors.load(File.join(path, 'adapter_model.safetensors')) }
      assert_equal wanted.keys.sort, actual.keys.sort
      wanted.each { |key, tensor| assert_values flat(tensor), actual[key], 2e-4 }
    end
  end

  def tokenizer
    @tokenizer ||= Tokenization::HuggingFaceTokenizer.from_file(File.join(FIXTURES, 'tokenizer.json'),
                                                                eos_token: '<eos>', pad_token: '<pad>')
  end

  def base_model(kind)
    type, key = kind == 'Reward' ? [Models::SequenceClassifier, :classifier] : [Models::CausalLM, :policy]
    model = type.new(Models::TransformerConfig.new(**MODELS[:config]))
    T::NoGradGuard.new do
      Models.named(model).each { |name, parameter| parameter.copy_(T.tensor(MODELS[key][name.to_sym])) }
    end
    model
  end
end
