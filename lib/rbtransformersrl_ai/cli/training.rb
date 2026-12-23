# frozen_string_literal: true

module RbTransformersRLAI
  class CLI
    # Jeden trening: wczytuje model i dane, uczy i zapisuje wynik w output_dir.
    class Training
      REPORTERS = { 'jsonl' => JsonlLogCallback, 'csv' => CsvLogCallback }.freeze
      private_constant :REPORTERS

      # options: wynik Arguments#parse.
      def initialize(trainer_class, options, output)
        @trainer_class = trainer_class
        @options = options
        @script, @model = options.values_at(ScriptOptions, ModelOptions)
        @args = options.values.grep(TrainingConfig).first
        @output = output
      end

      def run
        @script.require.each { |file| require File.expand_path(file) }
        trainer = @trainer_class.new(**common_options, **method_options)
        trainer.train(resume_from_checkpoint: @script.resume_from_checkpoint)
        @output.puts('Training completed.')
        @output.puts("Model saved to #{trainer.save_model}.")
        trainer
      end

      private

      def common_options
        datasets = load_datasets
        callbacks = [PrintCallback.new(@output), *@script.report_to.map { |name| REPORTERS.fetch(name).new }]
        { model: load_model, tokenizer: load_tokenizer(@model.model_name_or_path), args: @args, callbacks: callbacks,
          train_dataset: datasets[:train], eval_dataset: datasets[:test],
          peft_config: @model.peft_config(reward? ? 'SEQ_CLS' : 'CAUSAL_LM') }
      end

      def method_options
        if (rewards = @options[RewardOptions]) then reward_options(rewards)
        elsif (teacher = @options[TeacherOptions])
          { teacher_model: Models::CausalLM.from_pretrained(teacher.teacher_model_name_or_path, dtype: dtype) }
        else
          {}
        end
      end

      # Zbiór testowy jest potrzebny tylko z eval_steps.
      def load_datasets
        script = @script
        train = if script.datasets then Dataset.mixture(script.datasets)
                else Dataset.load(script.dataset_name, split: script.dataset_train_split)
                end
        return train.train_test_split(test_size: script.test_split_size, seed: @args.seed) if script.test_split_size

        { train: train, test: (load_test_split if @args.eval_steps) }
      end

      def load_test_split
        path = @script.dataset_name
        raise ConfigurationError, 'eval_steps requires test_split_size or a dataset directory with a test split' \
          unless !@script.datasets && File.directory?(path)

        Dataset.load(path, split: @script.dataset_test_split)
      end

      def load_model
        path = @model.model_name_or_path
        return Models::CausalLM.from_pretrained(path, dtype: dtype) unless reward?

        load_reward_model(path)
      end

      # Głowica modelu przyczynowego jest losowana, więc zależy od seed.
      def load_reward_model(path)
        RbTorchAI.manual_seed(@args.seed)
        Models::SequenceClassifier.from_pretrained(path, dtype: dtype)
      end

      def load_tokenizer(path)
        return Tokenization::HuggingFaceTokenizer.from_pretrained(path) if File.file?(File.join(path, 'tokenizer.json'))

        bytes = Tokenization::ByteTokenizer.new
        return bytes if Models::TransformerConfig.load(File.join(path, 'config.json')).vocab_size == bytes.vocab_size

        raise ConfigurationError, "#{path} has no tokenizer.json"
      end

      def dtype
        @model.dtype == 'auto' ? nil : @model.dtype.to_sym
      end

      def reward?
        @trainer_class == RewardTrainer
      end

      def reward_options(rewards)
        tokenizer = rewards.reward_model_name_or_path && load_tokenizer(rewards.reward_model_name_or_path)
        functions = rewards.reward_funcs.to_h { |name| [name, RewardLookup.call(name)] }
        return { reward_funcs: functions } unless tokenizer

        model = load_reward_model(rewards.reward_model_name_or_path)
        { reward_funcs: { 'reward_model' => model, **functions }, reward_tokenizers: [tokenizer] }
      end
    end
  end
end
