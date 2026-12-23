# frozen_string_literal: true

require_relative 'test_helper'
require 'minitest/mock'

# Wyniki szablonów zapisane przez Transformers (tools/hugging_face_reference.py).
class JinjaTest < Minitest::Test
  include TestSupport

  REFERENCE = JSON.parse(File.read(File.join(__dir__, 'fixtures/hugging_face/templates.json')))
  TEMPLATES = File.expand_path('../lib/rbtransformersrl_ai/chat_templates', __dir__)

  # Szablony Llama 3.2 wstawiają dzisiejszą datę, więc testy używają dnia, w którym zapisano wyniki.
  RECORDED_AT = Time.new(*REFERENCE['date'].split('-').map(&:to_i), 12)

  def run(...) = Time.stub(:now, RECORDED_AT) { super }

  REFERENCE['snippets'].each_with_index do |snippet, index|
    define_method("test_snippet_#{index}") do
      result = Jinja::Template.new(snippet['source']).render(REFERENCE['variables'])
      assert_equal snippet['text'], result.text, snippet['source']
      assert_equal snippet['spans'], result.spans
    end
  end

  REFERENCE['templates'].each do |name, chats|
    define_method("test_template_#{name}") do
      template = ChatTemplates::JinjaTemplate.new(source(name), bos_token: '<s>', eos_token: '</s>')
      chats.each do |chat, expected|
        messages, options = REFERENCE['chats'][chat].then { |all| [all['messages'], all.except('messages')] }
        if expected['error']
          error = assert_raises(Jinja::TemplateError) { template.render(messages, **options.transform_keys(&:to_sym)) }
          assert_equal expected['error'], error.message
          next
        end
        result = template.render(messages, **options.transform_keys(&:to_sym))
        assert_equal expected['text'], result.text, chat
        assert_equal expected['spans'], result.assistant_spans, chat
      end
    end
  end

  def test_syntax_errors
    ['{{ a', '{% if a %}', '{% if %}x{% endif %}', '{% endif %}', '{{ a b }}', '{# x', '{% unknown %}', '{{ a[ }}',
     '{% for in l %}{% endfor %}', '{% set 1 = 2 %}', '{{ a ? }}', '{{ (1, 2 }}', '{% generation %}x', "{{ 'a }}",
     '{% if a %}{% endfor %}'].each do |source|
      error = assert_raises(Jinja::TemplateError, source) { Jinja::Template.new(source) }
      assert_match(/\ALine 1: /, error.message, source)
    end
    error = assert_raises(Jinja::TemplateError) { Jinja::Template.new("a\n{# b\n #}\n{{ 1 +\n }}") }
    assert_match(/\ALine 5: /, error.message)
  end

  def test_runtime_errors
    ["{{ raise_exception('stop') }}", '{{ missing.field }}', '{{ "a" + 1 }}', '{{ 1 < "a" }}', '{{ 1 / 0 }}',
     '{{ missing() }}', '{{ 1|unknown }}', '{{ 1 is unknown }}', '{% for i in 5 %}{% endfor %}', '{{ l[::0] }}',
     '{% set l.a = 1 %}', '{{ range(1000000) }}', '{{ "a".split(1, 2, 3) }}', '{{ "a"|join }}{{ 5|length }}',
     '{% for a, b in [1] %}{% endfor %}', '{% macro m() %}{% endmacro %}{{ m(1) }}'].each do |source|
      assert_raises(Jinja::TemplateError, source) { Jinja::Template.new(source).render('l' => [1]) }
    end
  end

  # Szablon z sieci nie może dotrzeć do metod Ruby.
  def test_ruby_methods_are_not_available
    ['{{ "ls".system }}', '{{ "a".class }}', '{{ l.instance_eval }}', '{{ d.send }}', '{{ x.path }}'].each do |source|
      assert_equal '', Jinja::Template.new(source).render(l: [1], d: {}, x: $stdout).text
    end
    assert_raises(Jinja::TemplateError) { Jinja::Template.new('{{ 1|send("exit") }}').render }
    assert_raises(Jinja::TemplateError) { Jinja::Template.new('{{ 1|field("a") }}').render }
    assert_equal '<IO>', Jinja::Template.new('{{ x }}').render(x: $stdout).text
  end

  def test_training_templates
    REFERENCE['templates'].each_key do |name|
      expected = name.end_with?('_training') ? nil : source("#{name}_training")
      training = ChatTemplates.training_template(source(name))
      expected ? assert_equal(expected, training) : assert_nil(training)
    end
    assert_equal source('qwen3_training'), ChatTemplates.training_template(source('qwen3').chomp)
    assert_raises(ConfigurationError) { ChatTemplates.training_template('{{ messages }}') }
  end

  private

  def source(name)
    File.read(File.join(TEMPLATES, "#{name}.jinja"))
  end
end
