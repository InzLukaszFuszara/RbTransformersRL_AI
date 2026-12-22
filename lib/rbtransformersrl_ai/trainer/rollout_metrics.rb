# frozen_string_literal: true

module RbTransformersRLAI
  # Miary odpowiedzi i nagród zapisywane przez GenerativeTrainer i RolloutTrainer.
  module RolloutMetrics
    private

    # Tabela ostatnich odpowiedzi dostępna jako RolloutTrainer#completions.
    def remember(rows, rollout, scores, result)
      rows.each_index.map do |index|
        { prompt: rows[index][:prompt], completion: rollout.completions[index],
          rewards: @rewards.names.zip(scores[index]).to_h, advantage: result.advantages[index] }
      end
    end

    def record_lengths(rollout)
      kept = rollout.lengths
      ended = kept.zip(rollout.completion_ids).reject { |_, ids| @rollout.truncated?(ids) }.map(&:first)
      track_tokens(rollout.prompt_ids.sum(&:length) + kept.sum)
      record_range('', kept)
      record_range('terminated_', ended.empty? ? [0] : ended)
      metrics.add('completions/clipped_ratio': 1 - ended.length.fdiv(kept.length))
    end

    def record_range(kind, lengths)
      metrics.add("completions/mean_#{kind}length": lengths.sum.fdiv(lengths.length),
                  "completions/min_#{kind}length": lengths.min, "completions/max_#{kind}length": lengths.max)
    end

    def record_rewards(scores, result)
      @rewards.names.each_with_index do |name, index|
        column = scores.map { |row| row[index] }
        add_known("rewards/#{name}/mean" => Advantages.mean(column),
                  "rewards/#{name}/std" => Advantages.deviation(column))
      end
      add_known(reward: Advantages.mean(result.rewards), reward_std: Advantages.deviation(result.rewards),
                frac_reward_zero_std: result.zero_std)
    end

    # Pomija miary, których nie da się policzyć, np. gdy funkcja nagrody zwróciła same nil.
    def add_known(values)
      metrics.add(values.compact)
    end
  end
end
