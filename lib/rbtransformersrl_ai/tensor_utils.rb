# frozen_string_literal: true

require 'rbtorch_ai/bytes'

module RbTransformersRLAI
  # Operacje na tensorach wspólne dla trenerów (trl/trainer/utils.py).
  module TensorUtils
    module_function

    # Zwalnia pamięć nieużywanych już tensorów. Ruby nie widzi ich rozmiaru, więc bez tego sprzątałby za rzadko i pamięć
    # rosłaby z każdym krokiem. Trwa około milisekundy.
    def release_memory
      GC.start(full_mark: false)
    end

    # Łączy listy liczb różnej długości w tensor 2D uzupełniony wartością padding_value.
    #
    #   TensorUtils.pad([[1, 2, 3], [4, 5]]) # [[1, 2, 3], [4, 5, 0]]
    def pad(rows, padding_value: 0, padding_side: :right, pad_to_multiple_of: nil, dtype: :int64)
      raise ArgumentError, "padding_side must be :left or :right, got #{padding_side.inspect}" \
        unless %i[left right].include?(padding_side)

      width = padded_width(rows, pad_to_multiple_of)
      padded = rows.map do |row|
        filler = [padding_value] * (width - row.length)
        padding_side == :right ? row + filler : filler + row
      end
      Torch.tensor(padded, dtype: dtype)
    end

    # Logarytm prawdopodobieństwa wskazanych klas: log_softmax i gather.
    def selective_log_softmax(logits, index)
      logits.log_softmax(-1).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    end

    # Entropia Shannona (w natach) rozkładu w ostatnim wymiarze.
    def entropy_from_logits(logits)
      log_probs = logits.log_softmax(-1)
      (log_probs.exp * log_probs).sum([-1]).neg
    end

    # Zamienia float16 i bfloat16 na float32, a pozostałe typy zostawia bez zmian.
    def full_precision(tensor)
      %i[float16 bfloat16].include?(tensor.dtype) ? tensor.to(dtype: :float32) : tensor
    end

    # Dzieli tensor na pierwszą i drugą połowę wierszy (wybrane i odrzucone).
    def halves(tensor)
      size = tensor.size(0) / 2
      [tensor.narrow(0, 0, size), tensor.narrow(0, size, size)]
    end

    # Średnia wartości z maską, 0.0 dla pustej maski.
    def masked_mean(values, mask)
      count = mask.sum.item
      count.zero? ? 0.0 : (values * mask).sum.item.fdiv(count)
    end

    # Płaska tablica Ruby z wartościami tensora.
    def to_flat_a(tensor)
      tensor.detach.to(device: 'cpu').contiguous.to_bytes(dtype: :float64).unpack('d*')
    end

    # Jak to_flat_a, ale z liczbami całkowitymi.
    def to_flat_ids(tensor)
      tensor.detach.to(device: 'cpu').contiguous.to_bytes(dtype: :int64).unpack('q*')
    end

    def padded_width(rows, multiple)
      width = rows.map(&:length).max || 0
      multiple ? width.fdiv(multiple).ceil * multiple : width
    end
    private_class_method :padded_width
  end
end
