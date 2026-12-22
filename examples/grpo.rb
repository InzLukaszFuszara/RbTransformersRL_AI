# frozen_string_literal: true

# GRPO na małym modelu od zera: nagroda rośnie z liczbą liter "a" w odpowiedzi.
# Uruchomienie: bundle exec ruby -Ilib examples/grpo.rb
require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

RbTorchAI.manual_seed(0)
tokenizer = Tokenization::ByteTokenizer.new
model = Models::CausalLM.new(
  Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 32, num_hidden_layers: 1,
                                num_attention_heads: 2)
)

args = GRPOConfig.new(max_steps: 100, learning_rate: 1e-2, per_device_train_batch_size: 32, num_generations: 8,
                      max_completion_length: 12, logging_steps: 10)
trainer = GRPOTrainer.new(
  model: model, tokenizer: tokenizer, args: args,
  train_dataset: [{ prompt: 'Napisz: ' }] * 8,
  reward_funcs: { litery_a: ->(completions:) { completions.map { |text| text.count('a') } } }
)
trainer.train

trainer.log_history.each { |entry| puts format('krok %<step>3d: nagroda %<reward>.2f', entry) }
puts trainer.completions.first[:completion]
abort 'Nagroda nie wzrosła' unless trainer.log_history.last[:reward] > trainer.log_history.first[:reward] + 1
