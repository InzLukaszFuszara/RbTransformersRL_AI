# frozen_string_literal: true

module RbTransformersRLAI
  # Odpowiedzi modelu na partię promptów: generowanie albo wynik rollout_func.
  class Rollout
    # Wiersze odpowiadają wierszom zbioru powtórzonym num_generations razy.
    # env_mask: 1 dla tokenów modelu, 0 dla tokenów wstawionych przez otoczenie (nil, gdy ich nie ma).
    # logprobs: logarytmy prawdopodobieństw z zewnętrznego generatora albo nil. extra: dodatkowe kolumny.
    Result = Struct.new(:prompt_ids, :completion_ids, :completions, :env_mask, :logprobs, :extra) do
      # Liczba tokenów modelu w każdej odpowiedzi.
      def lengths
        env_mask ? env_mask.map(&:sum) : completion_ids.map(&:length)
      end
    end

    # Koniec sekwencji, tokeny z konfiguracji modelu i, w rozmowach, token kończący wypowiedź asystenta w szablonie.
    def self.stop_ids(model, tokenizer, chat:)
      declared = model.respond_to?(:config) ? Array(model.config.eos_token_id) : []
      [tokenizer.eos_token_id, *declared, (tokenizer.end_of_turn_token_id if chat)].compact.uniq
    end

    # Tokeny kończące odpowiedź.
    attr_reader :stop_ids

    def initialize(trainer, rollout_func)
      @trainer = trainer
      @args = trainer.args
      @tokenizer = trainer.tokenizer
      @rollout_func = rollout_func
      @stop_ids = self.class.stop_ids(trainer.model, @tokenizer, chat: trainer.train_dataset[0][:prompt].is_a?(Array))
    end

    # rows: wiersze zbioru, seed: ziarno losowania tokenów.
    def call(rows, seed)
      prompts = rows.map { |row| row[:prompt] }
      output = @rollout_func ? external(prompts) : generated(rows, seed)
      completions = output[:completion_ids].zip(prompts).map { |ids, prompt| decode(ids, prompt) }
      extra = output.except(:prompt_ids, :completion_ids, :env_mask, :logprobs)
      Result.new(output[:prompt_ids], output[:completion_ids], completions, output[:env_mask], output[:logprobs], extra)
    end

    # Czy odpowiedź urwał limit długości?
    def truncated?(ids)
      !stop_ids.include?(ids.last) && ids.last != @tokenizer.pad_token_id
    end

    private

    def external(prompts)
      output = @rollout_func.call(prompts, @trainer).transform_keys(&:to_sym)
      missing = %i[prompt_ids completion_ids] - output.keys
      raise ArgumentError, "rollout_func must return #{missing.join(' and ')}" unless missing.empty?

      output
    end

    def generated(rows, seed)
      ids = rows.map do |row|
        DataUtils.token_ids(@tokenizer, row[:prompt], **template_options(row))
      end
      completions = @trainer.model.generate_batch(ids, max_new_tokens: @args.max_completion_length,
                                                       eos_token_id: stop_ids, **@args.sampling,
                                                       generator: Torch::Generator.new(seed))
      { prompt_ids: ids, completion_ids: completions }
    end

    def template_options(row)
      return {} if row[:prompt].is_a?(String)

      DataUtils.chat_options(row, add_generation_prompt: true, **(@args.chat_template_kwargs || {}))
    end

    def decode(ids, prompt)
      text = @tokenizer.decode(ids)
      prompt.is_a?(String) ? text : [{ role: 'assistant', content: text }]
    end
  end
end
