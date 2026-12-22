# frozen_string_literal: true

# Destylacja, ORPO i Online DPO na małych modelach od zera. Nauczyciel uczy się tekstu (SFT, ze średnią kroczącą wag),
# a uczeń przejmuje od niego odpowiedzi.
# Uruchomienie: bundle exec ruby -Ilib examples/distillation.rb
require 'tmpdir'
require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

RbTorchAI.manual_seed(0)
tokenizer = Tokenization::ByteTokenizer.new
build = lambda do |size|
  Models::CausalLM.new(Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: size,
                                                     num_hidden_layers: 1, num_attention_heads: 2))
end
answer = lambda do |model, prompt|
  tokenizer.decode(model.generate(tokenizer.encode(prompt).ids, max_new_tokens: 20,
                                                                eos_token_id: tokenizer.eos_token_id))
end
teacher = build.call(48)
student = build.call(32)

Dir.mktmpdir do |directory|
  average = BEMACallback.new(update_freq: 10, update_after: 20)
  SFTTrainer.new(model: teacher, tokenizer: tokenizer, train_dataset: [{ text: 'Ala ma kota.' }], callbacks: [average],
                 args: SFTConfig.new(output_dir: directory, max_steps: 100, learning_rate: 1e-2)).train
  puts "Średnia wag nauczyciela: Ala#{answer.call(average.running_model, 'Ala')}"
end

distillation = DistillationTrainer.new(
  model: student, teacher_model: teacher, tokenizer: tokenizer, train_dataset: [{ prompt: 'Ala' }] * 8,
  args: DistillationConfig.new(max_steps: 150, learning_rate: 1e-2, beta: 0.0, max_completion_length: 12,
                               logging_steps: 50)
)
distillation.train
distillation.log_history.each { |entry| puts format('Destylacja krok %<step>3d: strata %<loss>.4f', entry) }
puts "Uczeń: Ala#{answer.call(student, 'Ala')}"
abort 'Uczeń nie przejął odpowiedzi' unless answer.call(student, 'Ala') == answer.call(teacher, 'Ala')

pairs = [{ prompt: 'Niebo jest', chosen: ' niebieskie.', rejected: ' zielone.' }]
orpo = ORPOTrainer.new(model: student, tokenizer: tokenizer, train_dataset: pairs,
                       args: ORPOConfig.new(max_steps: 120, learning_rate: 5e-3, logging_steps: 40))
orpo.train
orpo.log_history.each { |entry| puts format('ORPO krok %<step>3d: strata %<loss>.4f', entry) }
abort 'ORPO nie wybiera lepszej odpowiedzi' unless answer.call(student, 'Niebo jest') == ' niebieskie.'

online = OnlineDPOTrainer.new(
  model: build.call(32), tokenizer: tokenizer, train_dataset: [{ prompt: 'Napisz: ' }] * 32,
  reward_funcs: { litery_a: ->(completions:) { completions.map { |text| text.count('a') } } },
  args: OnlineDPOConfig.new(max_steps: 60, learning_rate: 1e-2, per_device_train_batch_size: 32, beta: 0.3,
                            max_completion_length: 12, logging_steps: 20)
)
online.train
online.log_history.each { |entry| puts format('Online DPO krok %<step>3d: nagroda %<objective/scores>.2f', entry) }
scores = online.log_history.map { |entry| entry[:'objective/scores'] }
abort 'Nagroda nie wzrosła' unless scores.last > scores.first
