# frozen_string_literal: true

# Dostraja model z katalogu w formacie Hugging Face i zapisuje go w tym samym formacie:
#
#   bundle exec ruby -Ilib examples/hugging_face_model.rb katalog-modelu katalog-wyniku
#
# Bez argumentów tworzy mały losowy model Qwen3 w katalogu tymczasowym.
require 'tmpdir'
require 'rbtransformersrl_ai'
include RbTransformersRLAI # rubocop:disable Style/MixinUsage

SAMPLE_TOKENIZER = File.expand_path('../test/fixtures/tokenizer.json', __dir__)

def create_sample_model(directory)
  tokenizer = Tokenization::HuggingFaceTokenizer.from_file(SAMPLE_TOKENIZER, eos_token: '<eos>', pad_token: '<pad>',
                                                                             chat_template: ChatTemplates::ChatML.new)
  config = Models::TransformerConfig.new(model_type: 'qwen3', vocab_size: tokenizer.vocab_size)
  Models::CausalLM.new(config).save_pretrained(directory)
  tokenizer.save_pretrained(directory)
end

Dir.mktmpdir do |temporary|
  source = ARGV[0] || File.join(temporary, 'model').tap { |directory| create_sample_model(directory) }
  target = ARGV[1] || File.join(temporary, 'wynik')

  tokenizer = Tokenization::HuggingFaceTokenizer.from_pretrained(source)
  model = Models::CausalLM.from_pretrained(source, dtype: :float32)
  dialogue = [{ role: 'user', content: 'the cat ' }, { role: 'assistant', content: ' sat on the mat' }]

  SFTTrainer.new(
    model: model, tokenizer: tokenizer, train_dataset: [{ messages: dialogue }], callbacks: [PrintCallback.new],
    args: SFTConfig.new(max_steps: 5, learning_rate: 1e-3, assistant_only_loss: true, gradient_checkpointing: true)
  ).train

  model.save_pretrained(target)
  tokenizer.save_pretrained(target)
  puts "Zapisano: #{Dir.children(target).sort.join(', ')}"
end
