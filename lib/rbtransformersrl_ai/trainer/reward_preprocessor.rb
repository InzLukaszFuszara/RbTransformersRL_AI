# frozen_string_literal: true

module RbTransformersRLAI
  # Tokenizuje pary preferencji dla modelu nagrody do kolumn chosen_ids i rejected_ids.
  class RewardPreprocessor
    def initialize(tokenizer, args)
      @tokenizer = tokenizer
      @args = args
    end

    # Usuwa pary z odpowiedzią dłuższą niż max_length.
    def call(dataset)
      processed = dataset.column?(:chosen_ids) && dataset.column?(:rejected_ids)
      dataset = dataset.transform { |row| tokenize(row) } unless processed
      return dataset unless @args.max_length

      dataset.filter_rows do |row|
        row.values_at(:chosen_ids, :rejected_ids).all? do |ids|
          ids.length <= @args.max_length
        end
      end
    end

    private

    def tokenize(row)
      ids = row.fetch_values(:chosen, :rejected).map do |answer|
        answer = DataUtils.ensure_suffix(answer, @tokenizer.eos_token) if answer.is_a?(String)
        DataUtils.token_ids(@tokenizer, row.key?(:prompt) ? row[:prompt] + answer : answer,
                            **DataUtils.chat_options(row))
      end
      { chosen_ids: ids[0], rejected_ids: ids[1], **row.slice(:margin) }
    end
  end
end
