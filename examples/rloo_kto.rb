# frozen_string_literal: true

# RLOO i KTO na małym modelu od zera: RLOO uczy pisać litery "a", a KTO odróżniać dobre odpowiedzi od złych.
# Uruchomienie: bundle exec ruby -Ilib examples/rloo_kto.rb
require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

RbTorchAI.manual_seed(0)
tokenizer = Tokenization::ByteTokenizer.new
model = Models::CausalLM.new(
  Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 32, num_hidden_layers: 1,
                                num_attention_heads: 2)
)

rloo = RLOOTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: [{ prompt: 'Napisz: ' }] * 8,
  reward_funcs: { litery_a: ->(completions:) { completions.map { |text| text.count('a') } } },
  args: RLOOConfig.new(max_steps: 100, learning_rate: 1e-2, per_device_train_batch_size: 32, num_generations: 8,
                       max_completion_length: 12, logging_steps: 10)
)
rloo.train
rloo.log_history.each { |entry| puts format('RLOO krok %<step>3d: nagroda %<reward>.2f', entry) }
abort 'Nagroda nie wzrosła' unless rloo.log_history.last[:reward] > rloo.log_history.first[:reward] + 1

rated = [{ prompt: '2+2=', completion: '\boxed{4}' }, { prompt: '2+2=', completion: '\boxed{5}' },
         { prompt: '1/2+1/4=', completion: '\boxed{\frac{3}{4}}' }, { prompt: '1/2+1/4=', completion: '\boxed{0.7}' }]
grades = Rewards.accuracy_reward(completions: rated.map { |row| row[:completion] }, solution: %w[4 4 0.75 0.75])
rated = rated.zip(grades).map { |row, grade| row.merge(label: grade.positive?) }

kto = KTOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: rated,
                     args: KTOConfig.new(max_steps: 40, learning_rate: 5e-3, per_device_train_batch_size: 4,
                                         logging_steps: 10))
kto.train
kto.log_history.each { |entry| puts format('KTO krok %<step>3d: strata %<loss>.4f', entry) }
abort 'KTO nie rozróżnia odpowiedzi' unless kto.log_history.last[:'rewards/margins'].positive?
