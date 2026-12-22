# frozen_string_literal: true

require_relative 'test_helper'

class ChatTemplateTest < Minitest::Test
  include TestSupport

  FIXTURE = File.expand_path('fixtures/tokenizer.json', __dir__)
  MESSAGES = [{ role: 'user', content: 'the cat' }, { role: 'assistant', content: 'sat ' }].freeze
  SOURCE = '{% for m in messages %}{{ m.role }} : {{ m.content }}{{ eos_token }} {% endfor %}'

  def test_continue_final_message
    keeping = ChatTemplates::JinjaTemplate.new(SOURCE, eos_token: '<eos>')
    assert_equal 'user : the cat<eos> assistant : sat ', keeping.render(MESSAGES, continue_final_message: true).text
    trimming = ChatTemplates::JinjaTemplate.new(SOURCE.sub('m.content', 'm.content|trim'), eos_token: '<eos>')
    assert_equal 'user : the cat<eos> assistant : sat', trimming.render(MESSAGES, continue_final_message: true).text
    assert_raises(ArgumentError) { keeping.render([], continue_final_message: true) }
    assert_raises(ArgumentError) { keeping.render(MESSAGES, continue_final_message: true, add_generation_prompt: true) }
    ignoring = ChatTemplates::JinjaTemplate.new('{{ messages[0].content }}')
    assert_raises(ArgumentError) { ignoring.render(MESSAGES, continue_final_message: true) }
  end

  def test_tokenizer_from_directory
    template = [{ name: 'tool_use', template: 'x' }, { name: 'default', template: SOURCE }]
    [SOURCE, template].each do |chat_template|
      in_directory(eos_token: { content: '<eos>' }, pad_token: '<pad>', chat_template: chat_template) do |directory|
        words = Tokenization::HuggingFaceTokenizer.from_pretrained(directory)
        assert_equal ['<eos>', '<pad>'], [words.eos_token, words.pad_token]
        assert_equal 'user : the cat<eos> assistant : sat <eos> ', words.apply_chat_template(MESSAGES)
        changed = Tokenization::HuggingFaceTokenizer.from_pretrained(directory, pad_token: '<unk>')
        assert_equal '<unk>', changed.pad_token
      end
    end
  end

  def test_tokenizer_survives_saving
    in_directory(eos_token: '<eos>', chat_template: 'old', model_max_length: 77) do |directory|
      File.write(File.join(directory, 'chat_template.jinja'), SOURCE)
      saved = File.join(directory, 'saved')
      Tokenization::HuggingFaceTokenizer.from_pretrained(directory).save_pretrained(saved)
      loaded = Tokenization::HuggingFaceTokenizer.from_pretrained(saved)
      assert_equal SOURCE, loaded.chat_template.source
      assert_equal [loaded.eos_token_id], loaded.encode_chat([{ role: 'user', content: 'x' }])[:input_ids].last(1)
      assert_equal 77, JSON.parse(File.read(File.join(saved, 'tokenizer_config.json')))['model_max_length']
    end
  end

  def test_missing_template
    in_directory(eos_token: '<eos>') do |directory|
      words = Tokenization::HuggingFaceTokenizer.from_pretrained(directory)
      assert_raises(ConfigurationError) { words.apply_chat_template(MESSAGES) }
      assert_raises(ConfigurationError) { sft_labels(words, [{ messages: MESSAGES }]) }
    end
  end

  # assistant_only_loss zamienia znany szablon na wersję zaznaczającą odpowiedzi.
  def test_assistant_only_loss_uses_training_template
    file = File.expand_path('../lib/rbtransformersrl_ai/chat_templates/smollm2.jinja', __dir__)
    bytes = Tokenization::ByteTokenizer.new(chat_template: ChatTemplates::JinjaTemplate.new(File.read(file)))
    [{ messages: MESSAGES }, { prompt: MESSAGES.first(1), completion: MESSAGES.last(1) }].each do |row|
      assert_equal "sat <|im_end|>\n", sft_labels(bytes, [row])
    end
    unknown = Tokenization::ByteTokenizer.new(chat_template: ChatTemplates::JinjaTemplate.new(SOURCE))
    assert_raises(ConfigurationError) { sft_labels(unknown, [{ messages: MESSAGES }]) }
  end

  def test_tools_and_template_options_from_dataset
    source = '{{ tools|length if tools else 0 }}{{ style }}{% for m in messages %}{{ m.content }}{% endfor %}'
    bytes = Tokenization::ByteTokenizer.new(chat_template: ChatTemplates::JinjaTemplate.new(source))
    extra = { tools: [{ name: 'a' }, { name: 'b' }], chat_template_kwargs: { style: 'S' } }
    pair = { prompt: MESSAGES.first(1), chosen: MESSAGES.last(1), rejected: MESSAGES.first(1), **extra }
    prompt = DPOPreprocessor.new(bytes, DPOConfig.new).call(Dataset.wrap([pair]))[0][:prompt_ids]
    assert_equal '2Sthe cat', bytes.decode(prompt)
    chosen = RewardPreprocessor.new(bytes, RewardConfig.new).call(Dataset.wrap([pair]))[0][:chosen_ids]
    assert_equal '2Sthe catsat ', bytes.decode(chosen)
    row = SFTPreprocessor.new(bytes, SFTConfig.new).call(Dataset.wrap([{ messages: MESSAGES, **extra }]))[0]
    assert_equal '2Sthe catsat ', bytes.decode(row[:input_ids])
  end

  private

  def sft_labels(tokenizer, rows)
    args = SFTConfig.new(assistant_only_loss: true)
    labels = SFTPreprocessor.new(tokenizer, args).call(Dataset.wrap(rows))[0][:labels]
    tokenizer.decode(labels - [IGNORE_INDEX], skip_special_tokens: false)
  end

  def in_directory(settings)
    Dir.mktmpdir do |directory|
      FileUtils.cp(FIXTURE, File.join(directory, 'tokenizer.json'))
      File.write(File.join(directory, 'tokenizer_config.json'), JSON.generate(settings))
      yield directory
    end
  end
end
