# frozen_string_literal: true

module RbTransformersRLAI
  # Tworzy partię dla KTO. Tensory z początkiem kl_ zawierają prompty z niepasującymi odpowiedziami.
  class KTOCollator
    REFERENCE_COLUMNS = %i[ref_logps ref_kl_logps].freeze

    def initialize(pad_token_id:, max_length: nil, pad_to_multiple_of: nil)
      @pad_token_id = pad_token_id
      @max_length = max_length
      @pad_to_multiple_of = pad_to_multiple_of
    end

    # rows: Hashe z prompt_ids, completion_ids, label i opcjonalnie kl_completion_ids, ref_logps, ref_kl_logps.
    def call(rows)
      { **sequences(rows, :completion_ids), **other_sequences(rows), **references(rows),
        label: Torch.tensor(rows.map { |row| row[:label] }) }
    end

    private

    def references(rows)
      columns = REFERENCE_COLUMNS.select { |name| rows.first.key?(name) }
      columns.to_h { |name| [name, Torch.tensor(rows.map { |row| row[name] }, dtype: :float32)] }
    end

    def other_sequences(rows)
      return {} unless rows.first.key?(:kl_completion_ids)

      sequences(rows, :kl_completion_ids).transform_keys { |name| :"kl_#{name}" }
    end

    def sequences(rows, key)
      ids = rows.map { |row| truncate(row[:prompt_ids] + row[key]) }
      masks = rows.map { |row| truncate(([0] * row[:prompt_ids].length) + ([1] * row[key].length)) }
      { input_ids: pad(ids, @pad_token_id), attention_mask: pad(ids.map { |list| [1] * list.length }, 0),
        completion_mask: pad(masks, 0) }
    end

    def truncate(values)
      @max_length ? values.first(@max_length) : values
    end

    def pad(rows, value)
      TensorUtils.pad(rows, padding_value: value, pad_to_multiple_of: @pad_to_multiple_of)
    end
  end
end
