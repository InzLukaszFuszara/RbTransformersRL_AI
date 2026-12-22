# frozen_string_literal: true

require_relative 'test_helper'

class TokenizationTest < Minitest::Test
  include TestSupport

  MESSAGES = [{ role: 'user', content: 'Ile?' }, { role: 'assistant', content: 'Pięć' }].freeze

  def test_round_trip
    text = 'Zażółć gęślą jaźń 🙂'
    encoding = tokenizer.encode(text)
    assert_equal text, tokenizer.decode(encoding.ids)
    assert_equal text.bytes, encoding.ids
    assert_equal [text.length - 1, text.length], encoding.offsets.last
  end

  def test_special_tokens
    ids = tokenizer.encode("a#{tokenizer.eos_token}b").ids
    assert_equal [97, tokenizer.eos_token_id, 98], ids
    assert_equal 'ab', tokenizer.decode(ids)
    assert_equal 'a<|endoftext|>b', tokenizer.decode(ids, skip_special_tokens: false)
    refute_equal tokenizer.pad_token_id, tokenizer.eos_token_id
    assert_operator ids.max, :<, tokenizer.vocab_size
  end

  def test_unknown_id
    assert_raises(ArgumentError) { tokenizer.decode([9999]) }
  end

  def test_chat_template
    assert_equal "<|im_start|>user\nIle?<|im_end|>\n<|im_start|>assistant\nPięć<|im_end|>\n",
                 tokenizer.apply_chat_template(MESSAGES)
    assert tokenizer.apply_chat_template(MESSAGES.first(1), add_generation_prompt: true)
                    .end_with?("<|im_end|>\n<|im_start|>assistant\n")
    assert tokenizer.apply_chat_template(MESSAGES, continue_final_message: true).end_with?('Pięć')
  end

  def test_assistant_mask_covers_content_and_end_token
    encoded = tokenizer.encode_chat(MESSAGES)
    marked = encoded[:input_ids].zip(encoded[:assistant_masks]).select { |_, flag| flag == 1 }.map(&:first)
    assert_equal 'Pięć<|im_end|>', tokenizer.decode(marked, skip_special_tokens: false)
  end

  def test_hugging_face_tokenizer
    path = File.expand_path('fixtures/tokenizer.json', __dir__)
    words = Tokenization::HuggingFaceTokenizer.from_file(path, eos_token: '<eos>')
    assert_equal 'the cat sat', words.decode(words.encode('the cat sat').ids)
    assert_equal words.eos_token_id, words.pad_token_id
    missing = Tokenization::HuggingFaceTokenizer.from_file(path, eos_token: '<none>')
    assert_raises(ConfigurationError) { missing.eos_token_id }
  end
end
