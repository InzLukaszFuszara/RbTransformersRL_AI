# frozen_string_literal: true

module RbTransformersRLAI
  # Tworzy partię dla modelu nagrody: najpierw odpowiedzi wybrane, potem odrzucone.
  class RewardCollator
    def initialize(pad_token_id:, pad_to_multiple_of: nil)
      @pad_token_id = pad_token_id
      @pad_to_multiple_of = pad_to_multiple_of
    end

    # rows: Hashe z chosen_ids, rejected_ids i opcjonalnie margin.
    def call(rows)
      ids = rows.map { |row| row[:chosen_ids] } + rows.map { |row| row[:rejected_ids] }
      batch = { input_ids: pad(ids, @pad_token_id), attention_mask: pad(ids.map { |list| [1] * list.length }, 0) }
      batch[:margin] = Torch.tensor(rows.map { |row| row[:margin].to_f }, dtype: :float32) if rows.first.key?(:margin)
      batch
    end

    private

    def pad(rows, value)
      TensorUtils.pad(rows, padding_value: value, pad_to_multiple_of: @pad_to_multiple_of)
    end
  end
end
