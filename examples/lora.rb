# frozen_string_literal: true

# LoRA na małym modelu: SFT całego modelu, potem SFT z inną odpowiedzią, w którym uczy się tylko adapter.
# Uruchomienie: bundle exec ruby -Ilib examples/lora.rb
require 'tmpdir'
require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

RbTorchAI.manual_seed(0)
tokenizer = Tokenization::ByteTokenizer.new
model = Models::CausalLM.new(
  Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 64, num_hidden_layers: 2,
                                num_attention_heads: 4)
)
SFTTrainer.new(model: model, tokenizer: tokenizer,
               train_dataset: [{ prompt: 'Niebo jest', completion: ' zielone.' }],
               args: SFTConfig.new(max_steps: 60, learning_rate: 5e-3)).train

answer = lambda do |source|
  tokenizer.decode(source.generate(tokenizer.encode('Niebo jest').ids, max_new_tokens: 16,
                                                                       eos_token_id: tokenizer.eos_token_id))
end

SFTTrainer.new(model: model, tokenizer: tokenizer,
               train_dataset: [{ prompt: 'Niebo jest', completion: ' niebieskie.' }],
               args: SFTConfig.new(max_steps: 150, learning_rate: 1e-2),
               peft_config: LoraConfig.new(r: 8, lora_alpha: 16, target_modules: 'all-linear')).train
puts "Bez adaptera: #{model.without_adapter { answer.call(model) }}"
puts "Z adapterem:  #{answer.call(model)}"
abort 'Adapter nie zmienił odpowiedzi' unless answer.call(model) == ' niebieskie.'
abort 'Zmienił się model bazowy' unless model.without_adapter { answer.call(model) } == ' zielone.'

Dir.mktmpdir do |directory|
  model.save_adapter(directory) # adapter_config.json i adapter_model.safetensors, jak w PEFT
  puts "Adapter: #{File.size(File.join(directory, 'adapter_model.safetensors')) / 1024} KB"
end
expected = answer.call(model)
model.merge_adapter
abort 'Scalony model odpowiada inaczej' unless answer.call(model) == expected
