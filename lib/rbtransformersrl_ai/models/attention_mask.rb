# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Maska uwagi przyczynowej dla partii uzupełnionych i spakowanych.
    module AttentionMask
      module_function

      # Zwraca tensor logiczny [partia lub 1, 1, długość, past + długość]; prawda oznacza widoczny token.
      #
      # attention_mask ukrywa tokeny uzupełnienia. Bez niej zera w position_ids rozpoczynają kolejne
      # sekwencje wiersza, które nie widzą siebie nawzajem.
      # past: liczba wcześniejszych tokenów w KeyValueCache; attention_mask obejmuje także je.
      def build(length, device:, past: 0, attention_mask: nil, position_ids: nil)
        total = past + length
        causal = Torch.ones([length, total], dtype: :bool, device: device).tril(past).reshape([1, 1, length, total])
        return causal & visible(attention_mask, length, device) if attention_mask
        return causal & same_sequence(position_ids) if position_ids && past.zero?

        causal
      end

      # Token widzi zawsze siebie, aby softmax wiersza uzupełnienia nie dawał NaN.
      def visible(attention_mask, length, device)
        past = Torch.zeros([length, attention_mask.size(1) - length], device: device)
        itself = Torch.cat([past, Torch.eye(length, device: device)], 1).to(dtype: :bool)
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
