# frozen_string_literal: true

# Trening poleceniem rbtrl z plikiem YAML: tworzy mały model i dane, a potem uruchamia rbtrl sft z examples/sft.yaml.
# Uruchomienie: bundle exec ruby -Ilib examples/cli.rb
require 'tmpdir'
require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

RbTorchAI.manual_seed(0)
model = Models::CausalLM.new(
  Models::TransformerConfig.new(vocab_size: Tokenization::ByteTokenizer.new.vocab_size, hidden_size: 32,
                                num_hidden_layers: 1, num_attention_heads: 2)
)
command = [RbConfig.ruby, '-I', File.expand_path('../lib', __dir__), File.expand_path('../exe/rbtrl', __dir__)]

Dir.mktmpdir do |directory|
  model.save_pretrained(File.join(directory, 'model'))
  rows = Array.new(16) { |index| "{\"text\": \"Ala ma kota nr #{index}.\"}\n" }
  File.write(File.join(directory, 'dane.jsonl'), rows.join)
  success = system(*command, 'sft', '--config', File.join(__dir__, 'sft.yaml'), '--logging_steps', '20',
                   chdir: directory)
  abort 'Polecenie rbtrl nie powiodło się' unless success

  result = File.join(directory, 'wynik')
  puts "Pliki: #{Dir.children(result).sort.join(', ')}"
  losses = Dataset.load(File.join(result, 'log.jsonl')).filter_map { |row| row[:eval_loss] }
  abort 'Strata nie spadła' unless losses.last < losses.first
end
