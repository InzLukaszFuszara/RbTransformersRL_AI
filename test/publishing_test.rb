# frozen_string_literal: true

require_relative 'test_helper'
require 'open3'
require_relative 'parity_support'

class PublishingTest < Minitest::Test
  include ParitySupport

  TEXTS = [{ text: 'the cat sat' }, { text: 'a dog ran' }].freeze
  PAIRS = REFERENCE[:pairs]

  def trainer(directory, callbacks: [], model: policy, type: SFTTrainer, config: SFTConfig, rows: TEXTS, **options) # rubocop:disable Metrics/ParameterLists
    extra = options.slice(:peft_config)
    args = config.new(output_dir: directory, max_steps: 4, logging_steps: 1, learning_rate: 1e-3,
                      **options.except(:peft_config))
    type.new(**common(model, rows), args: args, callbacks: callbacks, **extra)
  end

  def json_lines(path) = File.readlines(path).map { |line| JSON.parse(line, symbolize_names: true) }

  def test_logs_match_the_history
    Dir.mktmpdir do |directory|
      subject = trainer(directory, callbacks: [JsonlLogCallback.new, CsvLogCallback.new], eval_steps: 2)
      subject.instance_variable_set(:@eval_dataset, subject.train_dataset)
      subject.train
      history = subject.log_history
      assert_equal 6, history.length
      assert_equal JSON.parse(JSON.generate(history), symbolize_names: true),
                   json_lines(File.join(directory, 'log.jsonl'))
      table = CSV.read(File.join(directory, 'log.csv'), headers: true)
      assert_equal(history.map { |entry| entry[:step].to_s }, table['step'])
      assert_equal(history.map { |entry| entry[:eval_loss]&.to_s }, table['eval_loss'])
    end
  end

  def test_logs_after_resume
    Dir.mktmpdir do |directory|
      callbacks = -> { [JsonlLogCallback.new, LogCompletionsCallback.new(prompts: ['the cat'], freq: 1)] }
      trainer(directory, callbacks: callbacks.call, save_steps: 2).train
      trainer(directory, callbacks: callbacks.call).train(resume_from_checkpoint: File.join(directory, 'checkpoint-2'))
      %w[log.jsonl completions.jsonl].each do |name|
        assert_equal([1, 2, 3, 4], json_lines(File.join(directory, name)).map { |row| row[:step] }, name)
      end
    end
  end

  def test_infinite_values_become_null
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'a', 'b.jsonl')
      JsonLines.new(path).append([{ loss: Float::NAN, step: 1 }])
      assert_equal [{ loss: nil, step: 1 }], json_lines(path)
    end
  end

  def test_completions_do_not_change_training
    Dir.mktmpdir do |directory|
      callback = LogCompletionsCallback.new(prompts: ['the cat', 'a dog', 'the'], freq: 2, max_new_tokens: 3)
      plain, logged = [[], [callback]].map do |callbacks|
        trainer(directory, callbacks: callbacks).tap(&:train)
      end
      assert_equal snapshot(plain.model), snapshot(logged.model)
      assert_predicate logged.model, :is_training
      assert_equal([2, 2, 2, 4, 4, 4], callback.table.map { |row| row[:step] })
      assert_equal logged.complete(['the cat'], max_new_tokens: 3).first, callback.table[3][:completion]
      assert_raises(ConfigurationError) do
        trainer(directory, callbacks: [LogCompletionsCallback.new(prompts: ['a'])]).train
      end
    end
  end

  def test_saved_model_loads_again
    Dir.mktmpdir do |directory|
      subject = trainer(directory)
      subject.train
      target = File.join(directory, 'moj-model')
      subject.save_model(target, dataset_name: 'ala/dane', base_model: 'ala/baza', tags: 'test')
      assert_equal snapshot(subject.model), snapshot(Models::CausalLM.from_pretrained(target))
      loaded = Tokenization::HuggingFaceTokenizer.from_pretrained(target)
      assert_equal subject.tokenizer.encode('the cat').ids, loaded.encode('the cat').ids
      card = File.read(File.join(target, 'README.md'))
      assert_equal({ 'base_model' => 'ala/baza', 'datasets' => 'ala/dane', 'library_name' => 'transformers',
                     'model_name' => 'moj-model', 'tags' => %w[generated_from_trainer trl sft test] },
                   YAML.safe_load(card.split("---\n")[1]))
      assert_includes card, 'fine-tuned version of [ala/baza](https://huggingface.co/ala/baza)'
    end
  end

  # Kod z karty musi działać.
  def test_quick_start_code_runs
    Dir.mktmpdir do |directory|
      policy.save_pretrained(File.join(directory, 'to/base/model'))
      [{}, { peft_config: LoraConfig.new(r: 2) }].each do |options|
        subject = trainer(File.join(directory, 'to/out'), **options)
        subject.train
        subject.save_model
        code = File.read(File.join(directory, 'to/out/README.md'))[/```ruby\n(.*?)```/m, 1]
        assert_equal !options.empty?, code.include?('load_adapter')
        output, = capture_io { eval(code.gsub('path/', "#{directory}/").sub(/^include.*/, '')) } # rubocop:disable Security/Eval
        refute_empty output
      end
    end
  end

  def test_card_of_every_method
    expected = { DPOTrainer => 'rafailov2023direct', ORPOTrainer => 'hong2024orpo', CPOTrainer => 'xu2024contrastive' }
    configs = { DPOTrainer => DPOConfig, ORPOTrainer => ORPOConfig, CPOTrainer => CPOConfig }
    expected.each do |type, key|
      card = ModelCard.new(trainer('x', type: type, config: configs[type], rows: PAIRS), model_name: 'm').to_s
      assert_includes card, "{#{key},"
      assert_includes card, 'has been trained using'
      refute_match(/\{\{ |\{%|\n\n\n/, card)
    end
    ModelCard::METHODS.each_value do |method|
      assert_includes File.read('lib/rbtransformersrl_ai/model_card/citations.bib'), "{#{method.key}," if method.key
    end
  end

  def test_card_of_custom_trainers
    named = Class.new(SFTTrainer)
    assert_includes ModelCard.new(trainer('x', type: named), model_name: 'm').to_s, 'trained with SFT.'
    rewards = trainer('x', model: classifier, type: RewardTrainer, config: RewardConfig, rows: PAIRS)
    card = ModelCard.new(rewards, model_name: 'm').to_s
    assert_includes card, 'SequenceClassifier'
    assert_includes card, 'reward-trainer'
  end

  # W terminalu z LC_ALL=C Ruby domyślnie czyta pliki jako US-ASCII.
  def test_card_without_utf8_locale
    code = <<~RUBY
      require 'rbtransformersrl_ai'
      include RbTransformersRLAI
      tokenizer = Tokenization::ByteTokenizer.new
      model = Models::CausalLM.new(Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 16))
      trainer = SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: [{ text: 'a' }])
      puts ModelCard.new(trainer, model_name: 'm').to_s.encoding
    RUBY
    output, status = Open3.capture2e({ 'LC_ALL' => 'C' }, RbConfig.ruby, '-I', File.expand_path('../lib', __dir__),
                                     '-e', code)
    assert_predicate status, :success?, output
    assert_equal 'UTF-8', output.strip
  end
end
