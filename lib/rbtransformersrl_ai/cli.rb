# frozen_string_literal: true

require 'rbtransformersrl_ai'
require_relative 'cli/options'
require_relative 'cli/arguments'
require_relative 'cli/reward_lookup'
require_relative 'cli/training'

module RbTransformersRLAI
  # Polecenie rbtrl: trening z wiersza poleceń lub pliku YAML.
  #
  #   rbtrl sft --model_name_or_path model --dataset_name dane.jsonl --output_dir wynik
  #   rbtrl dpo --config dpo.yaml --learning_rate 1e-6
  class CLI
    COMMANDS = {
      'sft' => [SFTTrainer, SFTConfig], 'dpo' => [DPOTrainer, DPOConfig], 'kto' => [KTOTrainer, KTOConfig],
      'reward' => [RewardTrainer, RewardConfig], 'grpo' => [GRPOTrainer, GRPOConfig, RewardOptions],
      'rloo' => [RLOOTrainer, RLOOConfig, RewardOptions],
      'distillation' => [DistillationTrainer, DistillationConfig, TeacherOptions]
    }.freeze
    # Błędy użytkownika, które polecenie wypisuje bez śladu stosu.
    ERRORS = [ConfigurationError, SystemCallError, LoadError, YAML::SyntaxError, JSON::ParserError].freeze
    private_constant :ERRORS

    def initialize(output: $stdout, errors: $stderr)
      @output = output
      @errors = errors
    end

    # Wykonuje polecenie i zwraca kod wyjścia.
    def run(argv)
      command, *rest = argv
      case command
      when nil, 'help', '--help', '-h' then usage(command ? 0 : 1)
      when 'version', '--version', '-v' then print("rbtrl #{VERSION}")
      when 'env' then print(environment)
      else train(command, rest)
      end
    rescue *ERRORS => e
      @errors.puts("rbtrl: #{e.message}")
      1
    end

    private

    def train(command, argv)
      trainer, *configs = COMMANDS.fetch(command) do
        raise ConfigurationError, "Unknown command #{command}. Expected one of #{COMMANDS.keys.join(', ')}, env"
      end
      arguments = Arguments.new([ScriptOptions, ModelOptions, *configs])
      return print("Usage: rbtrl #{command} [--config FILE] [options]\n\n#{arguments.help}") \
        if argv.intersect?(%w[
                             --help -h
                           ])

      Training.new(trainer, arguments.parse(argv), @output).run
      0
    end

    def usage(code)
      print(<<~TEXT)
        Usage: rbtrl COMMAND [--config FILE] [options]

        Training commands: #{COMMANDS.keys.join(', ')}
        Other commands: env (versions for bug reports), version, help

        Options of a command: rbtrl COMMAND --help
      TEXT
      code
    end

    def print(text)
      @output.puts(text)
      0
    end

    def environment
      versions = %w[rbtorch_ai tokenizers polars-df].to_h do |name|
        [name, Gem::Specification.stubs_for(name).map(&:version).max || 'not installed']
      end
      { 'rbtransformersrl_ai' => VERSION, 'TRL reference' => TRL_VERSION, 'Ruby' => RUBY_DESCRIPTION,
        'Platform' => RUBY_PLATFORM, **versions, 'CUDA available' => RbTorchAI::Cuda.is_available }
        .map { |name, value| "- #{name}: #{value}" }.join("\n")
    end
  end
end
