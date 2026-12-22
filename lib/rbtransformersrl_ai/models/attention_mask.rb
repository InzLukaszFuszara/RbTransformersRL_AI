# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Maska uwagi przyczynowej dla partii uzupełnionych i spakowanych.
    module AttentionMask
      module_function

      # Zwraca tensor logiczny [partia lub 1, 1, długość, długość]; prawda oznacza widoczny token.
      #
      # attention_mask ukrywa tokeny uzupełnienia. Bez niej zera w position_ids rozpoczynają kolejne
      # sekwencje wiersza, które nie widzą siebie nawzajem.
      def build(length, device:, attention_mask: nil, position_ids: nil)
        causal = Torch.ones([length, length], dtype: :bool, device: device).tril.reshape([1, 1, length, length])
        return causal & visible(attention_mask, length, device) if attention_mask
        return causal & same_sequence(position_ids) if position_ids

        causal
      end

      # Token widzi zawsze siebie, aby softmax wiersza uzupełnienia nie dawał NaN.
      def visible(attention_mask, length, device)
        itself = Torch.eye(length, device: device).to(dtype: :bool)
        attention_mask.ne(0).unsqueeze(1).unsqueeze(1) | itself
      end

      def same_sequence(position_ids)
        sequence = position_ids.eq(0).to(dtype: :int64).cumsum(1)
        sequence.unsqueeze(1).unsqueeze(-1).eq(sequence.unsqueeze(1).unsqueeze(1))
      end
      private_class_method :visible, :same_sequence
    end
  end
end
