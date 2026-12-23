# frozen_string_literal: true

module RbTransformersRLAI
  # Łączenie wag dwóch modeli.
  module Models
    # Nowy model z wagami między first (weight: 0) a second (weight: 1). Metoda linear miesza je liniowo, a slerp po
    # łuku, osobno w każdym tensorze.
    def self.merge(first, second, weight: 0.5, method: :linear)
      raise ArgumentError, 'weight must be between 0 and 1' unless weight.between?(0, 1)
      raise ArgumentError, "Unknown merge method #{method}, use linear or slerp" unless %i[linear
                                                                                           slerp].include?(method)

      merged = create_reference_model(first)
      return merged.tap { copy_parameters(second, merged, weight: weight) } if method == :linear

      others = named(second)
      raise ArgumentError, 'Models have different parameters' unless named(merged).keys == others.keys

      Torch::NoGradGuard.new { named(merged).each { |name, tensor| tensor.copy_(slerp(tensor, others[name], weight)) } }
      merged
    end

    # Prawie równoległe tensory miesza liniowo, jak mergekit.
    def self.slerp(first, second, weight)
      first, second = [first, second].map { |tensor| tensor.to(dtype: :float32) }
      cosine = ((first / first.norm) * (second / second.norm)).sum.item
      return first.lerp(second, weight) unless cosine.abs <= 0.9995

      angle = Math.acos(cosine)
      (first * arc(1 - weight, angle)) + (second * arc(weight, angle))
    end

    def self.arc(share, angle)
      Math.sin(share * angle) / Math.sin(angle)
    end
    private_class_method :slerp, :arc
  end
end
