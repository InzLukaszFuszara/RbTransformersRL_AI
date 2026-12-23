# frozen_string_literal: true

module RbTransformersRLAI
  # Dostrajanie i uczenie z preferencji naraz, bez modelu odniesienia (Odds Ratio Preference Optimization).
  # Dane jak w DPOTrainer.
  class ORPOTrainer < PairTrainer
    def initialize(args: ORPOConfig.new, **)
      super
    end

    private

    def pair_loss(scores, inputs, logits)
      logps = sequence_logps(scores, average: true)
      nll_loss = chosen_nll(inputs, logits)
      record_pairs(logps.map { |values| values * args.beta }, logps, nll_loss)
      nll_loss - (odds_ratio(logps) * args.beta)
    end

    # Średni logarytm sigmoidu ilorazu szans.
    def odds_ratio(logps)
      odds = logps.map { |values| values - log1mexp(values) }.reduce(:-)
      ratio = Torch.log_sigmoid(odds).mean
      metrics.add(log_odds_chosen: odds.mean.item, log_odds_ratio: ratio.item)
      ratio
    end

    # Zwykła strata modelu językowego dla promptu z wybraną odpowiedzią.
    def chosen_nll(inputs, logits)
      labels = inputs[:input_ids].masked_fill(inputs[:attention_mask].eq(0), IGNORE_INDEX)
      scores = TokenScores.new(TensorUtils.halves(logits).first, TensorUtils.halves(labels).first)
      scores.log_probs.sum.neg / scores.mask.sum
    end

    # log(1 - exp(x)) dla ujemnych x bez utraty dokładności.
    def log1mexp(values)
      near = values.gt(-::Math.log(2))
      Torch.where(near, values.masked_fill(~near, -0.5).expm1.neg.log, values.masked_fill(near, -1.0).exp.neg.log1p)
    end
  end
end
