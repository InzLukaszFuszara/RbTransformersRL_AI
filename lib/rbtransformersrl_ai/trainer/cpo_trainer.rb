# frozen_string_literal: true

module RbTransformersRLAI
  # Uczenie z preferencji bez modelu odniesienia (Contrastive Preference Optimization), także SimPO i AlphaPO.
  # Dane jak w DPOTrainer.
  class CPOTrainer < PairTrainer
    def initialize(args: CPOConfig.new, **)
      super
    end

    private

    def pair_loss(scores, _inputs, _logits)
      logps = sequence_logps(scores, average: %i[ipo simpo].include?(args.loss_type))
      rewards = logps.map { |values| reward(values) }
      nll_loss = chosen_nll(scores)
      record_pairs(rewards.map { |values| values * args.beta }, logps, nll_loss)
      losses(rewards.reduce(:-)).mean + (nll_loss * args.cpo_alpha)
    end

    def reward(logps)
      return logps if args.alpha.zero?

      ((logps * -args.alpha).exp - 1) / -args.alpha
    end

    def chosen_nll(scores)
      return Torch.zeros([1], device: args.device) if args.cpo_alpha.zero?

      log_probs, mask = [scores.log_probs, scores.mask].map { |values| TensorUtils.halves(values).first }
      log_probs.sum.neg / mask.sum
    end

    def losses(margins)
      scaled = margins * args.beta
      case args.loss_type
      when :hinge then Torch.relu(1 - scaled)
      when :ipo then (margins - (1 / (2 * args.beta))).square
      when :simpo then smoothed(scaled - args.simpo_gamma)
      else smoothed(scaled)
      end
    end

    def smoothed(logits)
      (Torch.log_sigmoid(logits) * (args.label_smoothing - 1)) -
        (Torch.log_sigmoid(logits.neg) * args.label_smoothing)
    end
  end
end
