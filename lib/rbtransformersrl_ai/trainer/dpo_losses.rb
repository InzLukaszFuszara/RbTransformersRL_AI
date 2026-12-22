# frozen_string_literal: true

module RbTransformersRLAI
  # Straty DPO dla par preferencji (DPOTrainer._compute_loss w TRL). Każda metoda prywatna o nazwie z
  # DPOConfig::LOSS_TYPES zwraca stratę każdej pary.
  class DPOLosses
    # Sumy logarytmów prawdopodobieństw odpowiedzi [pary], liczby tokenów odpowiedzi [pary] i strata SFT
    # wybranych odpowiedzi (skalar, potrzebny tylko dla :sft).
    Batch = Struct.new(:chosen_logps, :rejected_logps, :ref_chosen_logps, :ref_rejected_logps,
                       :chosen_lengths, :rejected_lengths, :sft_loss, keyword_init: true) do
      def chosen_logratios
        chosen_logps - ref_chosen_logps
      end

      def rejected_logratios
        rejected_logps - ref_rejected_logps
      end
    end

    # Największy wykładnik, dla którego exp mieści się w float32.
    MAX_EXPONENT = 80.0
    private_constant :MAX_EXPONENT

    def initialize(args)
      @args = args
      @beta = args.beta
      @smoothing = args.label_smoothing
    end

    # Ważona suma średnich strat. weights: opcjonalne wagi par (WPO).
    def call(batch, weights: nil)
      @args.loss_type.zip(@args.loss_weights).sum do |name, loss_weight|
        losses = send(name, batch)
        losses *= weights if weights
        losses.mean * loss_weight
      end
    end

    private

    # Wynik odpowiedzi: pochodna f-dywergencji dla ilorazu prawdopodobieństw.
    def score(logratios)
      case @args.f_divergence_type
      when :reverse_kl then logratios
      when :forward_kl then 1 - logratios.neg.exp
      when :js_divergence then log_sigmoid(logratios) + Math.log(2)
      when :alpha_divergence then alpha_score(logratios)
      end
    end

    # Dla współczynnika 1 granicą jest odwrotna KL.
    def alpha_score(logratios)
      power = @args.f_alpha_divergence_coef - 1.0
      return logratios if power.abs < 1e-6

      ((logratios * power).clamp(nil, MAX_EXPONENT).exp - 1.0) / power
    end

    # Przewaga wybranej odpowiedzi pomnożona przez beta.
    def margin(batch)
      (score(batch.chosen_logratios) - score(batch.rejected_logratios)) * @beta
    end

    # Różnica wyników na token.
    def mean_margin(batch)
      (score(batch.chosen_logratios) / batch.chosen_lengths.clamp(1)) -
        (score(batch.rejected_logratios) / batch.rejected_lengths.clamp(1))
    end

    def sigmoid(batch)
      log_sigmoid(margin(batch)).neg
    end

    def hinge(batch)
      (1 - margin(batch)).relu
    end

    def ipo(batch)
      (mean_margin(batch) - (1 / (2 * @beta))).square
    end

    def exo_pair(batch)
      logits = margin(batch)
      win = logits.sigmoid * (log_sigmoid(logits) - Math.log(1 - @smoothing))
      lose = logits.neg.sigmoid * (log_sigmoid(logits.neg) - Math.log(@smoothing))
      win + lose
    end

    def nca_pair(batch)
      chosen = batch.chosen_logratios * @beta
      rejected = batch.rejected_logratios * @beta
      log_sigmoid(chosen).neg - (log_sigmoid(chosen.neg) * 0.5) - (log_sigmoid(rejected.neg) * 0.5)
    end

    def robust(batch)
      logits = margin(batch)
      clean = log_sigmoid(logits) * (1 - @smoothing)
      flipped = log_sigmoid(logits.neg) * @smoothing
      (flipped - clean) / (1 - (2 * @smoothing))
    end

    def bco_pair(batch)
      log_sigmoid(batch.chosen_logratios * @beta).neg - log_sigmoid(batch.rejected_logratios * -@beta)
    end

    def sppo_hard(batch)
      (batch.chosen_logratios - (0.5 / @beta)).square + (batch.rejected_logratios + (0.5 / @beta)).square
    end

    def aot(batch)
      policy = batch.chosen_logps - batch.rejected_logps
      reference = batch.ref_chosen_logps - batch.ref_rejected_logps
      smoothed(sorted(policy) - sorted(reference))
    end

    def aot_unpaired(batch)
      smoothed(sorted(batch.chosen_logratios) - sorted(batch.rejected_logratios))
    end

    def apo_zero(batch)
      (1 - (batch.chosen_logratios * @beta).sigmoid) + (batch.rejected_logratios * @beta).sigmoid
    end

    def apo_down(batch)
      chosen = batch.chosen_logratios
      (chosen * @beta).sigmoid + (1 - ((chosen - batch.rejected_logratios) * @beta).sigmoid)
    end

    def discopop(batch)
      logits = margin(batch)
      share = (logits / @args.discopop_tau).sigmoid
      (log_sigmoid(logits).neg * (1 - share)) + (logits.neg.exp * share)
    end

    def sft(batch)
      batch.sft_loss.unsqueeze(0)
    end

    def sigmoid_norm(batch)
      log_sigmoid(mean_margin(batch) * @beta).neg
    end

    # log(σ(z) + a·σ(-z)); dla label_smoothing 0 to zwykła strata :sigmoid.
    def udpo(batch)
      return sigmoid(batch) if @smoothing.zero?

      logits = margin(batch)
      ratio = @smoothing / (1 - @smoothing)
      root = Math.sqrt(ratio)
      Torch.logaddexp(log_sigmoid(logits), log_sigmoid(logits.neg) + Math.log(ratio)) * (-(1 + root) / (1 - root))
    end

    def smoothed(delta)
      (log_sigmoid(delta * @beta) * (@smoothing - 1)) - (log_sigmoid(delta * -@beta) * @smoothing)
    end

    def sorted(values)
      Torch.sort(values, 0).first
    end

    def log_sigmoid(values)
      Torch.log_sigmoid(values)
    end
  end
end
