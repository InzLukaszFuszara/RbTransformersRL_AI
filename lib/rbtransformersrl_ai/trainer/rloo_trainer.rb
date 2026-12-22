# frozen_string_literal: true

module RbTransformersRLAI
  # REINFORCE Leave-One-Out: nagrodę odpowiedzi porównuje ze średnią pozostałych odpowiedzi na ten sam prompt.
  #
  #   krotko = ->(completions:) { completions.map { |text| -text.length } }
  #   RLOOTrainer.new(model: model, tokenizer: tokenizer, reward_funcs: krotko,
  #                   train_dataset: [{ prompt: 'Napisz wiersz: ' }] * 8, args: RLOOConfig.new).train
  #
  # Argumenty konstruktora i funkcji nagrody opisuje RolloutTrainer.
  class RLOOTrainer < RolloutTrainer
    def initialize(args: RLOOConfig.new, **options)
      super
    end

    private

    # Kara KL wymaga prawdopodobieństw modelu z chwili generowania.
    def needs_old_logps?
      super || !args.beta.zero?
    end

    def advantages(scores, count, tensors)
      penalties = ref_model ? divergences(tensors) : [0.0] * scores.length
      LeaveOneOut.new(weights: @weights, clip: args.reward_clip_range, normalize: args.normalize_advantages)
                 .call(scores, group_size: count, penalties: penalties)
    end

    # Suma różnic logarytmów prawdopodobieństw każdej odpowiedzi razy beta.
    def divergences(tensors)
      mask = tensors[:loss_mask].to(dtype: :float32)
      difference = tensors[:old_logps] - tensors[:ref_logps]
      metrics.add(kl: TensorUtils.masked_mean(difference, mask))
      TensorUtils.to_flat_a((difference * mask).sum([1]) * args.beta)
    end

    def compute_loss(inputs, _num_items)
      scores = token_scores(model, inputs)
      mask = inputs[:loss_mask].to(dtype: :float32)
      metrics.add(entropy: TensorUtils.masked_mean(scores.entropy, mask))
      old_logps = inputs[:old_logps] || scores.log_probs.detach
      clipped_loss(((scores.log_probs - old_logps) * mask).sum([1]).exp, inputs[:advantages].squeeze(1))
    end

    # ratio: iloraz prawdopodobieństw całej odpowiedzi teraz i w chwili generowania.
    def clipped_loss(ratio, advantages)
      bounds = [1 - args.epsilon, 1 + args.epsilon_high]
      record_bounds(ratio.lt(bounds.first) & advantages.lt(0), ratio.gt(bounds.last) & advantages.gt(0))
      Torch.min(ratio * advantages, ratio.clamp(*bounds) * advantages).mean.neg
    end

    def record_bounds(below, above)
      record_clipping('low', :min, below)
      record_clipping('high', :max, above)
      record_clipping('region', nil, below | above)
    end

    def record_clipping(name, extreme, clipped)
      clipped = clipped.to(dtype: :float32)
      metrics.add("clip_ratio/#{name}_mean": clipped.mean.item)
      metrics.add("clip_ratio/#{name}_#{extreme}": clipped.public_send(extreme).item) if extreme
    end
  end
end
