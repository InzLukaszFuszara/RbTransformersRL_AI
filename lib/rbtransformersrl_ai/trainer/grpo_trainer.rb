# frozen_string_literal: true

module RbTransformersRLAI
  # Uczenie przez wzmacnianie z nagrodami względem grupy odpowiedzi (Group Relative Policy Optimization).
  #
  #   krotko = ->(completions:) { completions.map { |text| -text.length } }
  #   GRPOTrainer.new(model: model, tokenizer: tokenizer, reward_funcs: krotko,
  #                   train_dataset: [{ prompt: 'Napisz wiersz: ' }] * 8, args: GRPOConfig.new).train
  #
  # Argumenty konstruktora i funkcji nagrody opisuje RolloutTrainer.
  class GRPOTrainer < RolloutTrainer
    def initialize(args: GRPOConfig.new, **options)
      @losses = GRPOLosses.new(args)
      super
    end

    private

    def reset_state
      super
      @entropy_bonus = EntropyBonus.new(args)
    end

    def training_step(batches)
      @accumulation = batches.length
      loss = super
      if @entropy_bonus.enabled?
        @entropy_bonus.step
        metrics.add(entropy_coef: @entropy_bonus.coef)
      end
      loss
    end

    def advantages(scores, count, _tensors)
      Advantages.compute(scores, group_size: count, weights: @weights, scale: args.scale_rewards,
                                 aggregation: args.multi_objective_aggregation)
    end

    def entropy_gradient?
      @entropy_bonus.enabled?
    end

    def compute_loss(inputs, _num_items)
      batch = loss_inputs(inputs)
      loss, values = @losses.call(batch, inputs[:num_items].fdiv(training? ? args.steps_per_generation : 1))
      metrics.add(values)
      return loss unless @entropy_bonus.enabled?

      metrics.add(policy_loss: loss.item / (token_normalized? && training? ? @accumulation : 1))
      loss - @entropy_bonus.call(batch.entropies, @losses.active_mask(batch), track: training?)
    end

    def loss_inputs(inputs)
      scores = token_scores(model, inputs)
      GRPOLosses::Batch.new(
        logps: scores.log_probs, old_logps: inputs[:old_logps] || scores.log_probs.detach,
        sampling_logps: inputs[:sampling_logps], ref_logps: inputs[:ref_logps], advantages: inputs[:advantages],
        entropies: scores.entropy, mask: inputs[:loss_mask].to(dtype: :float32)
      )
    end

    # TRL zapisuje miarę policy_loss tych strat już podzieloną przez liczbę akumulowanych partii.
    def token_normalized?
      %i[dapo cispo vespo].include?(args.loss_type)
    end
  end
end
