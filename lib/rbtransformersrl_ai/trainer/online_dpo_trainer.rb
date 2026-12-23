# frozen_string_literal: true

module RbTransformersRLAI
  # DPO na odpowiedziach pisanych w czasie treningu: z dwóch odpowiedzi na prompt lepsza jest ta z wyższą nagrodą.
  #
  #   krotko = ->(completions:) { completions.map { |text| -text.length } }
  #   OnlineDPOTrainer.new(model: model, tokenizer: tokenizer, reward_funcs: krotko,
  #                        train_dataset: [{ prompt: 'Napisz wiersz: ' }], args: OnlineDPOConfig.new).train
  #
  # Argumenty funkcji nagrody opisuje Rewarded, rollout_func: GenerativeTrainer.
  class OnlineDPOTrainer < GenerativeTrainer
    include Rewarded
    include ReferenceModel

    def initialize(reward_funcs:, args: OnlineDPOConfig.new, ref_model: nil, reward_tokenizers: nil, **options)
      prepare_rewards(reward_funcs, args, options.fetch(:tokenizer), reward_tokenizers)
      super(args: args, **options)
      prepare_reference(ref_model)
    end

    # Współczynnik beta bieżącej epoki.
    def beta
      return args.beta unless args.beta.is_a?(Array)

      args.beta[global_step / steps_per_epoch] || args.beta.last
    end

    private

    def batch(dataset, indices)
      seed = (args.seed * 1_000_003) + (global_step * 1009) + indices.first
      generate(indices.map { |index| dataset[index] }, 2, seed)
    end

    def completion_tensors(rows, rollout, _count, tensors)
      scores = reward_scores(rows, rollout)
      ended = rollout.completion_ids.map { |ids| !@rollout.truncated?(ids) }
      rewards = Advantages.weighted(scores, @weights).zip(ended).map { |reward, stop| penalized(reward, stop) }
      metrics.add('val/contain_eos_token': ended.count(true).fdiv(ended.length))
      remember_rewards(rows, rollout, scores)
      record_scores(rewards)
      { ref_logps: Torch::NoGradGuard.new { batched_logps(ref_model, tensors) }, **ranked(rewards) }
    end

    def penalized(reward, ended)
      (reward || 0.0) - (ended ? 0.0 : args.missing_eos_penalty || 0.0)
    end

    # Numery wierszy lepszych i gorszych odpowiedzi. Przy remisie lepsza jest pierwsza.
    def ranked(rewards)
      pairs = rewards.each_slice(2).with_index.map do |(first, second), index|
        first >= second ? [2 * index, (2 * index) + 1] : [(2 * index) + 1, 2 * index]
      end
      %i[chosen rejected].zip(pairs.transpose).to_h { |name, places| [name, Torch.tensor(places, device: args.device)] }
    end

    def remember_rewards(rows, rollout, scores)
      @completions = rows.each_index.map do |index|
        { prompt: rows[index][:prompt], completion: rollout.completions[index],
          rewards: @rewards.names.zip(scores[index]).to_h }
      end
    end

    def record_scores(rewards)
      margins = rewards.each_slice(2).map { |first, second| (first - second).abs }
      @mean_reward = rewards.sum.fdiv(rewards.length)
      metrics.add('objective/scores': @mean_reward, 'objective/scores_margin': margins.sum.fdiv(margins.length))
    end

    # Bez temperatury, jak w TRL.
    def token_scores(source, inputs)
      TokenScores.new(*completion_logits(source, inputs))
    end

    def compute_loss(inputs, _num_items)
      mask = inputs[:loss_mask].to(dtype: :float32)
      logps = (token_scores(model, inputs).log_probs * mask).sum([1])
      changes = logps - (inputs[:ref_logps] * mask).sum([1])
      chosen, rejected = [changes, logps].map { |values| pairs(values, inputs) }.transpose
      record_objective(changes, logps)
      record_pairs([chosen, rejected])
      losses(chosen.first - rejected.first).mean
    end

    # [lepsze, gorsze] z wartości wszystkich odpowiedzi.
    def pairs(values, inputs)
      inputs.values_at(:chosen, :rejected).map { |places| values.index_select(0, places) }
    end

    def losses(margins)
      return (margins - (1 / (2 * beta))).square if args.loss_type == :ipo

      Torch.log_sigmoid(margins * beta).neg
    end

    def record_objective(changes, logps)
      divergence = changes.mean.item
      metrics.add('objective/kl': divergence, 'objective/non_score_reward': -beta * divergence,
                  'objective/rlhf_reward': @mean_reward - (beta * divergence),
                  'objective/entropy': -logps.mean.item, beta: beta)
    end

    def record_pairs(groups)
      chosen, rejected = groups.map { |changes, _| changes.detach * beta }
      means = { 'rewards/chosen': chosen, 'rewards/rejected': rejected, 'rewards/margins': chosen - rejected,
                'rewards/accuracies': chosen.gt(rejected).to(dtype: :float32),
                'logps/chosen': groups.first.last, 'logps/rejected': groups.last.last }
      metrics.add(means.transform_values { |values| values.mean.item })
    end
  end
end
