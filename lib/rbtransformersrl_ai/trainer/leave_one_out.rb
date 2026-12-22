# frozen_string_literal: true

module RbTransformersRLAI
  # Przewagi RLOO: nagroda odpowiedzi minus średnia nagroda pozostałych odpowiedzi na ten sam prompt.
  class LeaveOneOut
    # weights: wagi funkcji nagrody, clip: zakres [od, do] nagród, normalize: czy sprowadzić przewagi do średniej 0
    # i odchylenia 1?
    def initialize(weights:, clip: nil, normalize: false)
      @weights = weights
      @clip = clip
      @normalize = normalize
    end

    # scores i group_size: jak w Advantages.compute, penalties: liczby odejmowane od nagród po przycięciu.
    def call(scores, group_size:, penalties:)
      rewards = Advantages.weighted(scores, @weights)
      groups = rewards.zip(penalties).map { |reward, penalty| penalize(reward, penalty) }.each_slice(group_size)
      advantages = groups.flat_map { |group| group.map { |reward| advantage(reward, group) } }
      advantages = Advantages.standardized(advantages, advantages.length).first if @normalize
      Advantages::Result.new(advantages.map { |value| value || 0.0 }, rewards, zero_spread(groups, group_size))
    end

    private

    def penalize(reward, penalty)
      return unless reward

      (@clip ? reward.clamp(*@clip) : reward) - penalty
    end

    # nil bez nagrody albo bez innych ocenionych odpowiedzi. Pojedyncza odpowiedź na prompt ma przewagę 0.
    def advantage(reward, group)
      return 0.0 if group.length == 1

      known = group.compact
      reward - ((known.sum - reward) / (known.length - 1)) if reward && known.length > 1
    end

    # Udział promptów, dla których wszystkie nagrody są równe.
    def zero_spread(groups, group_size)
      spreads = groups.map { |group| Advantages.spread(group, group_size) }
      spreads.count { |spread| spread && spread <= 1e-8 }.fdiv(spreads.length)
    end
  end
end
