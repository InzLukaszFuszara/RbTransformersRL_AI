# frozen_string_literal: true

require_relative 'test_helper'
require 'rbtransformersrl_ai/cli'

# Funkcje nagrody podawane w poleceniach.
module CliRewards
  LENGTH = ->(completions:) { completions.map(&:length) }

  def self.letters(completions:, **)
    completions.map { |text| text.count('a') }
  end
end

class CLITest < Minitest::Test
  include TestSupport

  PAIRS = Array.new(4) { |index| { prompt: "pytanie #{index}", chosen: ' tak', rejected: ' nie' } }.freeze
  ROWS = {
    'sft' => [{ text: 'ala ma kota' }] * 4, 'dpo' => PAIRS, 'reward' => PAIRS,
    'kto' => PAIRS.each_with_index.map do |row, index|
      { prompt: row[:prompt], completion: ' tak', label: index.even? }
    end,
    'grpo' => PAIRS.map { |row| row.slice(:prompt) }, 'rloo' => PAIRS.map { |row| row.slice(:prompt) },
    'distillation' => PAIRS.map { |row| row.slice(:prompt) }
  }.freeze
  EXTRA = {
    'grpo' => %w[--reward_funcs CliRewards.letters CliRewards::LENGTH --reward_weights 1 0.5 --num_generations 2],
    'rloo' => %w[--reward_funcs CliRewards::LENGTH --num_generations 2]
  }.freeze

  def setup
    @directory = Dir.mktmpdir
    @model = File.join(@directory, 'model')
    tiny_model.save_pretrained(@model)
  end

  def teardown
    FileUtils.remove_entry(@directory)
  end

  def path(name) = File.join(@directory, name)

  def rbtrl(*argv)
    output, errors = Array.new(2) { StringIO.new }
    code = CLI.new(output: output, errors: errors).run(argv)
    [code, output.string, errors.string]
  end

  def dataset(rows, name = 'dane.jsonl')
    FileUtils.mkdir_p(File.dirname(path(name)))
    File.write(path(name), rows.map { |row| "#{JSON.generate(row)}\n" }.join)
    path(name)
  end

  def train(command, *arguments, rows: ROWS.fetch(command))
    rbtrl(command, '--model_name_or_path', @model, '--dataset_name', dataset(rows), '--output_dir', path('wynik'),
          '--max_steps', '2', '--logging_steps', '1', '--per_device_train_batch_size', '2', *arguments)
  end

  def parse(*argv, configs: [GRPOConfig])
    CLI::Arguments.new(configs).parse(argv).fetch(configs.first)
  end

  ROWS.each_key do |command|
    define_method(:"test_#{command}") do
      short = CLI::COMMANDS.fetch(command)[1] < GenerativeConfig ? %w[--max_completion_length 4] : []
      teacher = command == 'distillation' ? ['--teacher_model_name_or_path', other_model] : []
      code, output, errors = train(command, *short, *teacher, *EXTRA.fetch(command, []))
      assert_equal 0, code, errors
      assert_includes output, "Model saved to #{path('wynik')}."
      type = command == 'reward' ? Models::SequenceClassifier : Models::CausalLM
      refute_equal snapshot(tiny_model).first, snapshot(type.from_pretrained(path('wynik'))).first
      assert_equal 2, File.readlines(path('wynik/log.jsonl')).length
      assert_path_exists path('wynik/README.md')
    end
  end

  def other_model
    path('nauczyciel').tap { |directory| tiny_model(seed: 3).save_pretrained(directory) }
  end

  def test_yaml_file_and_overrides
    File.write(path('sft.yaml'), <<~YAML)
      env: { RBTRL_TEST: 7 }
      model_name_or_path: #{@model}
      datasets:
        - { path: #{dataset(ROWS['sft'])}, fraction: 1 }
        - { path: #{dataset(ROWS['sft'], 'drugi.jsonl')}, fraction: 1 }
      test_split_size: 0.25
      output_dir: #{path('wynik')}
      learning_rate: 1e-3
      max_steps: 9
      eval_steps: 1
      logging_steps: 1
      report_to: [jsonl, csv]
      use_peft: true
      lora_r: 2
      lora_target_modules: all-linear
    YAML
    code, output, errors = rbtrl('sft', '--config', path('sft.yaml'), '--max_steps=1')
    assert_equal 0, code, errors
    assert_equal '7', ENV.delete('RBTRL_TEST')
    assert_includes output, 'eval_loss='
    adapter = JSON.parse(File.read(path('wynik/adapter_config.json')))
    assert_equal [2, 32, 'all-linear', 'CAUSAL_LM'], adapter.values_at('r', 'lora_alpha', 'target_modules', 'task_type')
    assert_equal 2, CSV.read(path('wynik/log.csv'), headers: true).length
  end

  def test_reward_model_adapter_has_a_head
    code, _, errors = train('reward', '--use_peft', '--report_to', 'none')
    assert_equal 0, code, errors
    assert_equal 'SEQ_CLS', JSON.parse(File.read(path('wynik/adapter_config.json')))['task_type']
    refute_path_exists path('wynik/log.jsonl')
  end

  def test_reward_model_and_required_file
    Models::SequenceClassifier.from_causal_lm(tiny_model).save_pretrained(path('nagroda'))
    File.write(path('nagrody.rb'), "module CliRequired\n  def self.one(completions:) = completions.map { 1 }\nend\n")
    code, output, errors = train('grpo', '--num_generations', '2', '--max_completion_length', '4',
                                 '--reward_model_name_or_path', path('nagroda'), '--require', path('nagrody.rb'),
                                 '--reward_funcs', 'CliRequired.one', 'get_repetition_penalty_reward')
    assert_equal 0, code, errors
    assert_includes output, 'rewards/reward_model/mean='
    assert_includes output, 'rewards/CliRequired.one/mean=1'
  end

  def test_test_split_from_a_directory
    dataset(ROWS['sft'], 'zbior/train.jsonl')
    dataset(ROWS['sft'].first(1), 'zbior/test.jsonl')
    code, output, errors = train('sft', '--dataset_name', path('zbior'), '--eval_steps', '2')
    assert_equal 0, code, errors
    assert_equal 1, output.scan('eval_loss=').length
  end

  def test_resume
    train('sft', '--save_steps', '1')
    full = snapshot(Models::CausalLM.from_pretrained(path('wynik')))
    code, = train('sft', '--resume_from_checkpoint', path('wynik/checkpoint-1'))
    assert_equal 0, code
    assert_values full, snapshot(Models::CausalLM.from_pretrained(path('wynik')))
  end

  def test_values
    args = parse('--learning_rate', '1e-3', '--reward_weights', '0.3', '-2', '--no_shuffle_dataset', '--max-steps', '5',
                 '--loss_type', 'grpo', '--chat_template_kwargs', '{"enable_thinking": false}', '--min_p', 'none',
                 '--output_dir', '007')
    assert_equal [1e-3, [0.3, -2], false, 5, :grpo], args.to_h.values_at(:learning_rate, :reward_weights,
                                                                         :shuffle_dataset, :max_steps, :loss_type)
    assert_equal({ enable_thinking: false }, args.chat_template_kwargs)
    assert_nil args.min_p
    assert_equal '007', args.output_dir
    assert_equal %i[ipo hinge], parse('--loss_type', 'ipo', 'hinge', configs: [DPOConfig]).loss_type
    assert parse('--packing', configs: [SFTConfig]).packing
    refute parse('--packing', 'false', configs: [SFTConfig]).packing
  end

  def test_option_names_are_unique
    CLI::COMMANDS.each_value do |_, *configs|
      names = [CLI::ScriptOptions, CLI::ModelOptions, *configs].flat_map { |config| config.options.keys }
      assert_equal names.uniq, names
    end
  end

  def test_errors
    ok = ['--model_name_or_path', @model, '--dataset_name', dataset(ROWS['sft'])]
    { %w[train] => /Unknown command/, %w[sft --learnin_rate 1] => /Did you mean learning_rate/,
      %w[sft 5] => /Unexpected argument 5/, %w[sft --learning_rate 1 2] => /takes one value/,
      %w[sft --learning_rate] => /requires a value/, %w[sft] => /Set dataset_name/,
      ['sft', *ok, '--eval_steps', '1'] => /requires test_split_size/,
      ['sft', *ok, '--report_to', 'wandb'] => /Unknown report_to: wandb/,
      ['sft', *ok, '--dataset_name', 'brak.jsonl'] => /No such file/,
      ['distillation', *ok] => /Set teacher_model/,
      ['grpo', *ok, '--reward_funcs', 'brak'] => /Unknown reward function brak/,
      ['grpo', *ok, '--reward_funcs', 'get_cosine_scaled_reward'] => /needs arguments/ }.each do |argv, message|
      code, _, errors = rbtrl(*argv)
      assert_equal 1, code
      assert_match message, errors
    end
  end

  def test_information
    assert_equal [0, "rbtrl #{VERSION}\n", ''], rbtrl('--version')
    assert_match(/rbtorch_ai: \d/, rbtrl('env')[1])
    assert_includes rbtrl('help')[1], 'rloo'
    assert_equal 1, rbtrl.first
    assert_match(/--beta \(default: 0.1\)/, rbtrl('dpo', '--help')[1])
  end
end
