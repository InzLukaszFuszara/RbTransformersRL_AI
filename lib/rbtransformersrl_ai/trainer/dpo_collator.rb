# frozen_string_literal: true

module RbTransformersRLAI
  # Tworzy partię dla DPO: najpierw wszystkie odpowiedzi wybrane, potem odrzucone.
  class DPOCollator
    REFERENCE_COLUMNS = %i[ref_chosen_logps ref_rejected_logps].freeze

    def initialize(pad_token_id:, max_length: nil, truncation_mode: :keep_start, pad_to_multiple_of: nil)
      @pad_token_id = pad_token_id
      @max_length = max_length
      @truncation_mode = truncation_mode
      @pad_to_multiple_of = pad_to_multiple_of
    end

    # rows: Hashe z prompt_ids, chosen_ids, rejected_ids i opcjonalnie ref_chosen_logps, ref_rejected_logps.
    def call(rows)
      sequences = %i[chosen_ids rejected_ids].flat_map { |key| rows.map { |row| sequence(row[:prompt_ids], row[key]) } }
      ids, masks = sequences.transpose
      { input_ids: pad(ids, @pad_token_id), attention_mask: pad(ids.map { |list| [1] * list.length }, 0),
        completion_mask: pad(masks, 0), **references(rows) }
    end

    private

    def sequence(prompt, completion)
      [truncate(prompt + completion), truncate(([0] * prompt.length) + ([1] * completion.length))]
    end

    def truncate(values)
      return values unless @max_length

      @truncation_mode == :keep_start ? values.first(@max_length) : values.last(@max_length)
    end

    def pad(rows, value)
      TensorUtils.pad(rows, padding_value: value, pad_to_multiple_of: @pad_to_multiple_of)
    end

    def references(rows)
      columns = REFERENCE_COLUMNS.select { |name| rows.first.key?(name) }
      columns.to_h { |name| [name, Torch.tensor(rows.map { |row| row[name] }, dtype: :float32)] }
    end
  end
end
