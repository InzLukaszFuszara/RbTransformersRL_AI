# frozen_string_literal: true

module RbTransformersRLAI
  module MathAnswer
    # Łączy dwa odczyty wyrażenia z \pm, dla plusa i minusa.
    module Variants
      module_function

      # x = \pm 3 to x = {3, -3}, a 1 \pm 2 to {3, -1}.
      def merge(plus, minus)
        if plus.is_a?(Relation) && minus.is_a?(Relation) && plus.left == minus.left
          return Relation.new(plus.name, plus.left, merge(plus.right, minus.right))
        end

        Group.new(:set, [plus, minus].flat_map do |value|
          value.is_a?(Group) && value.kind == :set ? value.items : [value]
        end)
      end
    end
  end
end
