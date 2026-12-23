# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Oszczędza pamięć treningu: wyniki pośrednie bloku nie są przechowywane, tylko liczone drugi raz w backward.
    # Gradienty są takie same, także z dropout, bo stan generatora jest odtwarzany.
    module GradientCheckpointing
      # Bloki, na które wskazują grafy. Słabe odwołania nie przedłużają życia modelu.
      LAYERS = ObjectSpace::WeakMap.new
      private_constant :LAYERS

      # Węzeł grafu wykonujący blok bez śledzenia, a w backward ponownie ze śledzeniem.
      class Segment < Torch::Autograd::Function
        def self.forward(context, inputs)
          state = GradientCheckpointing.generator(inputs.first).get_state
          context.save_for_backward([*inputs, state])
          [Torch::NoGradGuard.new { GradientCheckpointing.call(inputs) }]
        end

        def self.backward(context, gradients)
          *inputs, state = context.get_saved_variables
          hidden = inputs.first.detach.requires_grad_(true)
          GradientCheckpointing.replay(hidden, state) do
            GradientCheckpointing.call([hidden, *inputs.drop(1)]).backward(gradients.first)
          end
          [hidden.grad, *Array.new(inputs.length - 1)]
        end
      end

      module_function

      # Wykonuje layer.forward(hidden, rotary, mask).
      def run(layer, hidden, rotary, mask)
        id = layer.object_id
        LAYERS[id] = layer
        # Bez gradientu wejścia graf pominąłby węzeł razem z wagami bloku.
        hidden = hidden.detach.requires_grad_(true) unless hidden.requires_grad
        Segment.apply([hidden, *rotary, mask, Torch.tensor([id])]).first
      end

      # Wykonuje blok wskazany przez ostatni tensor.
      def call(inputs)
        hidden, cos, sin, mask, id = inputs
        layer = LAYERS[id.item] || raise('The model was garbage collected before backward')
        layer.forward(hidden, [cos, sin], mask)
      end

      # Wykonuje blok kodu ze śledzeniem gradientu i podanym stanem generatora, a potem przywraca obecny stan.
      def replay(tensor, state, &)
        current = generator(tensor).get_state
        generator(tensor).set_state(state)
        Torch::C10::AutoGradMode.new(true, &)
      ensure
        generator(tensor).set_state(current) if current
      end

      def generator(tensor)
        Torch.global_context.default_generator(tensor.device)
      end
    end
  end
end
