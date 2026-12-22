# frozen_string_literal: true

module RbTransformersRLAI
  # Miary następnego tokenu dla każdej pozycji, jak FusedCausalLMOutput w TRL. Tensory mają kształt
  # [partia, długość - 1] i zera tam, gdzie etykieta to -100. Tylko log_probs śledzi gradient.
  class TokenScores
    # Logarytm prawdopodobieństwa etykiety.
    attr_reader :log_probs
    # Entropia rozkładu następnego tokenu.
    attr_reader :entropy
    # Logarytm sumy kwadratów prawdopodobieństw (WPO).
    attr_reader :log_sum_sq_probs
    # Średni logit po słowniku.
    attr_reader :mean_logits
    # 1.0, gdy etykieta jest najbardziej prawdopodobnym tokenem.
    attr_reader :top1
    # 1.0 dla etykiet innych niż -100.
    attr_reader :mask

    # logits: [partia, długość, słownik], labels: [partia, długość]; etykiety są przesuwane o jeden token.
    def initialize(logits, labels)
      length = labels.size(1) - 1
      # Funkcje straty są liczone w pełnej precyzji także dla modeli float16 i bfloat16.
      logits = TensorUtils.full_precision(logits.narrow(1, 0, length))
      labels = labels.narrow(1, 1, length)
      kept = labels.ne(IGNORE_INDEX)
      @mask = kept.to(dtype: logits.scalar_type)
      targets = labels.masked_fill(~kept, 0)
      all_log_probs = logits.log_softmax(-1)
      @log_probs = all_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * @mask
      Torch::NoGradGuard.new { measure(logits.detach, all_log_probs.detach, targets) }
    end

    private

    def measure(logits, log_probs, targets)
      @entropy = (log_probs.exp * log_probs).sum([-1]).neg * @mask
      @log_sum_sq_probs = (log_probs * 2).logsumexp([-1]) * @mask
      @mean_logits = logits.mean([-1]) * @mask
      @top1 = logits.argmax(-1).eq(targets).to(dtype: logits.scalar_type) * @mask
    end
  end
end
