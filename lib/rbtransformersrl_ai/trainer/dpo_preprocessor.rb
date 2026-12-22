# frozen_string_literal: true

module RbTransformersRLAI
  # Tokenizuje pary preferencji dla DPO do kolumn prompt_ids, chosen_ids i rejected_ids.
  class DPOPreprocessor
    COLUMNS = %i[prompt_ids chosen_ids rejected_ids].freeze

    def initialize(tokenizer, args)
      @tokenizer = tokenizer
      @args = args
    end

    # Usuwa pary, w których sam prompt wypełnia max_length i nie zostaje miejsce na odpowiedź.
    def call(dataset)
      dataset = dataset.transform { |row| tokenize(row) } unless COLUMNS.all? { |name| dataset.column?(name) }
      return dataset unless @args.max_length && @args.truncation_mode == :keep_start

      dataset.filter_rows { |row| row[:prompt_ids].length < @args.max_length }
    end

    private

    def tokenize(row)
      prompt, *answers = DataUtils.maybe_extract_prompt(row).fetch_values(:prompt, :chosen, :rejected)
      answers = answers.map { |text| DataUtils.ensure_suffix(text, @tokenizer.eos_token) } if prompt.is_a?(String)
      length, (chosen, rejected) = DataUtils.tokenize_continuations(@tokenizer, prompt, answers,
                                                                    **DataUtils.chat_options(row))
      { prompt_ids: chosen.first(length), chosen_ids: chosen.drop(length), rejected_ids: rejected.drop(length) }
    end
  end
end
