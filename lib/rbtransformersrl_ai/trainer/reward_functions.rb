# frozen_string_literal: true

module RbTransformersRLAI
  # Lista funkcji nagrody trenera: obiekty z metodą call albo modele SequenceClassifier.
  class RewardFunctions
    # Funkcja ma nazwę używaną w miarach i listę przyjmowanych argumentów (nil oznacza wszystkie).
    Entry = Struct.new(:name, :function, :accepted)

    attr_reader :names

    # functions: funkcja, model, tablica albo Hash nazwa => funkcja.
    # tokenizers: tokenizery modeli nagrody w kolejności functions, domyślnie tokenizer trenera.
    def initialize(functions, tokenizer:, tokenizers: nil, chat_options: {})
      named = functions.is_a?(Hash) ? functions : name_functions(list(functions))
      raise ConfigurationError, 'reward_funcs must not be empty' if named.empty?

      @names = named.keys.map(&:to_s)
      @entries = named.values.each_with_index.map do |function, index|
        entry(@names[index], function, list(tokenizers)[index] || tokenizer, chat_options)
      end
    end

    # Zwraca dla każdej odpowiedzi tablicę nagród kolejnych funkcji. arguments: argumenty funkcji nagrody.
    def call(**arguments)
      @entries.map { |entry| column(entry, arguments) }.transpose
    end

    private

    def list(value)
      value.is_a?(Array) ? value : [value]
    end

    def name_functions(functions)
      names = functions.each_with_index.map { |function, index| default_name(function) || "reward_#{index}" }
      names = names.each_with_index.map { |name, index| names.count(name) > 1 ? "#{name}_#{index}" : name }
      names.zip(functions).to_h
    end

    def default_name(function)
      return function.class.name.split('::').last if function.is_a?(Torch::Nn::Module)

      function.name if function.respond_to?(:name)
    end

    def entry(name, function, tokenizer, chat_options)
      if function.is_a?(Torch::Nn::Module)
        Models.freeze(function)
        return Entry.new(name, ->(**arguments) { model_rewards(function, tokenizer, chat_options, arguments) })
      end
      raise ConfigurationError, "Reward function #{name} must respond to call" unless function.respond_to?(:call)

      Entry.new(name, function, accepted_names(function))
    end

    # Funkcja bez **opcji dostaje tylko argumenty, które wymienia.
    def accepted_names(function)
      signature = function.respond_to?(:parameters) ? function : function.method(:call)
      kinds = signature.parameters
      return if kinds.any? { |kind, _| kind == :keyrest }

      kinds.filter_map { |kind, name| name if %i[key keyreq].include?(kind) }
    end

    def column(entry, arguments)
      expected = arguments.fetch(:completions).length
      rewards = entry.function.call(**(entry.accepted ? arguments.slice(*entry.accepted) : arguments))
      rewards = rewards.is_a?(Torch::Tensor) ? TensorUtils.to_flat_a(rewards) : rewards.to_a
      raise ArgumentError, "Reward function #{entry.name} returned #{rewards.length} rewards, expected #{expected}" \
        if rewards.length != expected

      rewards.map { |reward| number(reward) }
    end

    # W tensorze nie ma nil, więc brak nagrody oznacza w nim NaN, jak w TRL.
    def number(reward)
      reward = reward.item if reward.is_a?(Torch::Tensor)
      reward = reward&.to_f
      reward unless reward&.nan?
    end

    def model_rewards(model, tokenizer, chat_options, arguments)
      rows = arguments.fetch_values(:prompts, :completions).transpose.map do |prompt, completion|
        conversation_ids(tokenizer, prompt + completion, chat_options)
      end
      device = model.parameters.first.device
      ids = TensorUtils.pad(rows, padding_value: tokenizer.pad_token_id).to(device: device)
      mask = TensorUtils.pad(rows.map { |row| [1] * row.length }).to(device: device)
      TensorUtils.to_flat_a(Torch::NoGradGuard.new { model.forward(ids, attention_mask: mask) })
    end

    def conversation_ids(tokenizer, value, chat_options)
      return DataUtils.token_ids(tokenizer, value, **chat_options) if value.is_a?(Array)

      tokenizer.encode(value, add_special_tokens: false).ids
    end
  end
end
