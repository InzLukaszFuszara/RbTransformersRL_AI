# frozen_string_literal: true

# Uczy mały losowy model zdań (SFT), potem preferencji (DPO), a na końcu trenuje model nagrody.
# Uruchomienie: bundle exec ruby -Ilib examples/sft_dpo_reward.rb

require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

RbTorchAI.manual_seed(1)
tokenizer = Tokenization::ByteTokenizer.new
config = Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 64, num_hidden_layers: 2)
model = Models::CausalLM.new(config)
callbacks = [PrintCallback.new]

answer = lambda do |prompt|
  ids = model.generate(tokenizer.encode(prompt).ids, max_new_tokens: 30, eos_token_id: tokenizer.eos_token_id)
  tokenizer.decode(ids)
end

puts '== SFT'
texts = ['Niebo jest niebieskie.', 'Niebo jest zielone.', 'Trawa jest zielona.', 'Trawa jest niebieska.']
SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: texts.map { |text| { text: text } },
               callbacks: callbacks, args: SFTConfig.new(max_steps: 60, learning_rate: 5e-3, logging_steps: 20)).train

puts '== DPO'
pairs = [{ prompt: 'Niebo jest', chosen: ' niebieskie.', rejected: ' zielone.' },
         { prompt: 'Trawa jest', chosen: ' zielona.', rejected: ' niebieska.' }]
DPOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: pairs, callbacks: callbacks,
               args: DPOConfig.new(max_steps: 20, learning_rate: 2e-4, beta: 0.5, logging_steps: 10)).train
pairs.each { |pair| puts "#{pair[:prompt]}#{answer.call(pair[:prompt])}" }

puts '== Model nagrody'
rewarder = Models::SequenceClassifier.from_causal_lm(model)
RewardTrainer.new(model: rewarder, tokenizer: tokenizer, train_dataset: pairs, callbacks: callbacks,
                  args: RewardConfig.new(max_steps: 20, learning_rate: 1e-3)).train
