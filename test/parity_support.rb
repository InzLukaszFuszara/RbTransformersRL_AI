# frozen_string_literal: true

require 'tokenizers'

# Modele, zbiory i sprawdzanie wyników wspólne dla testów zgodności z TRL.
module ParitySupport
  include TestSupport

  FIXTURES = File.expand_path('fixtures', __dir__)
  REFERENCE = JSON.parse(File.read(File.join(FIXTURES, 'trl_reference.json')), symbolize_names: true)
  # Nazwy miar dodawanych przez Trainer, których gem nie zapisuje albo zapisuje inaczej.
  SKIPPED = %i[step].freeze

  private

  def check(expected, trainer, watched: 'model.layers.0.self_attn.q_proj.weight')
    trainer.train
    assert_equal expected[:logs].length, trainer.log_history.length
    expected[:logs].zip(trainer.log_history) { |log, actual| check_log(log, actual) }
    weight = Models.named(trainer.model).fetch(watched)
    assert_values expected[:weight], weight, 2e-4
  end

  def check_log(expected, actual)
    expected.except(*SKIPPED).each do |name, value|
      assert_in_delta value, actual.fetch(name), [value.abs * 1e-3, 1e-4].max, "#{name} in step #{expected[:step]}"
    end
  end

  def options(expected)
    { logging_steps: 1, max_steps: expected[:logs].length, learning_rate: 1e-2, warmup_steps: 1, **expected[:options] }
  end

  def common(model, rows)
    path = File.join(FIXTURES, 'tokenizer.json')
    words = Tokenization::HuggingFaceTokenizer.from_file(path, eos_token: '<eos>', pad_token: '<pad>')
    { model: model, tokenizer: words, train_dataset: rows }
  end

  def policy = filled(Models::CausalLM, :policy)
  def reference = filled(Models::CausalLM, :reference)
  def classifier = filled(Models::SequenceClassifier, :classifier)

  def filled(type, key)
    model = type.new(Models::TransformerConfig.new(**REFERENCE[:config]))
    values = REFERENCE[key]
    assert_equal values.keys.map(&:to_s).sort, Models.named(model).keys.sort
    T::NoGradGuard.new do
      Models.named(model).each { |name, parameter| parameter.copy_(T.tensor(values[name.to_sym])) }
    end
    model
  end
end
