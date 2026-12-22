# frozen_string_literal: true

module RbTransformersRLAI
  # Tworzy partię dla SFT (DataCollatorForLanguageModeling w TRL). Zwykłe wiersze dostają attention_mask,
  # a spakowane (seq_lengths) i sklejone (padding_free) position_ids liczone od zera w każdej sekwencji.
  class SFTCollator
    def initialize(pad_token_id:, padding_free: false, pad_to_multiple_of: nil)
      @pad_token_id = pad_token_id
      @padding_free = padding_free
      @pad_to_multiple_of = pad_to_multiple_of
    end

    # rows: Hashe z input_ids oraz opcjonalnie labels i seq_lengths.
    def call(rows)
      rows = rows.map { |row| { labels: row[:input_ids], **row } }
      return per_sequence(rows) if @padding_free || rows.first.key?(:seq_lengths)

      { input_ids: pad(rows.map { |row| row[:input_ids] }, @pad_token_id),
        labels: pad(rows.map { |row| row[:labels] }, IGNORE_INDEX),
        attention_mask: pad(rows.map { |row| [1] * row[:input_ids].length }, 0) }
    end

    private

    def per_sequence(rows)
      columns = [rows.map { |row| row[:input_ids] }, rows.map { |row| row[:labels] },
                 rows.map { |row| positions(row) }]
      columns = columns.map { |lists| [lists.flatten(1)] } if @padding_free
      ids, labels, position_ids = columns
      position_ids = number_padding(position_ids)
      { input_ids: pad(ids, @pad_token_id), labels: mask_starts(pad(labels, IGNORE_INDEX), position_ids),
        position_ids: position_ids }
    end

    def positions(row)
      (row[:seq_lengths] || [row[:input_ids].length]).flat_map { |length| (0...length).to_a }
    end

    # Uzupełnienie wiersza jest osobną sekwencją z pozycjami od zera.
    def number_padding(rows)
      width = pad(rows, 0).size(1)
      Torch.tensor(rows.map { |row| row + (0...(width - row.length)).to_a })
    end

    # Pierwszy token sekwencji nie jest przewidywany z końca poprzedniej.
    def mask_starts(labels, position_ids)
      labels.masked_fill(position_ids.eq(0), IGNORE_INDEX)
    end

    def pad(rows, value)
      TensorUtils.pad(rows, padding_value: value, pad_to_multiple_of: @pad_to_multiple_of)
    end
  end
end
