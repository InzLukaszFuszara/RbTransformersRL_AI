# frozen_string_literal: true

module RbTransformersRLAI
  # Modele i ich warstwy.
  module Models
    # Normalizacja RMS z uczoną skalą.
    class RMSNorm < Torch::Nn::Module
      def initialize(size, eps)
        super('rms_norm')
        @eps = eps
        @weight = register_parameter('weight', Torch.ones([size]))
      end

      def forward(input)
        input * (input.square.mean([-1], true) + @eps).rsqrt * @weight
      end
    end

    # Sieć SwiGLU.
    class FeedForward < Torch::Nn::Module
      def initialize(config)
        super('mlp')
        sizes = [config.hidden_size, config.intermediate_size]
        @gate = register_module('gate_proj', Models.linear(*sizes))
        @up = register_module('up_proj', Models.linear(*sizes))
        @down = register_module('down_proj', Models.linear(*sizes.reverse))
      end

      def forward(input)
        @down.forward(Torch.silu(@gate.forward(input)) * @up.forward(input))
      end
    end

    # Uwaga wielogłowicowa z RoPE i opcjonalnym współdzieleniem kluczy (GQA).
    class Attention < Torch::Nn::Module
      def initialize(config)
        super('self_attn')
        @config = config
        width = config.hidden_size
        shared = config.head_size * config.num_key_value_heads
        @query = register_module('q_proj', Models.linear(width, width))
        @key = register_module('k_proj', Models.linear(width, shared))
        @value = register_module('v_proj', Models.linear(width, shared))
        @output = register_module('o_proj', Models.linear(width, width))
      end

      # rotary: para [cos, sin], mask: tensor logiczny (prawda oznacza widoczny token).
      def forward(input, rotary, mask)
        batch, length, width = input.sizes
        query = rotate(split(@query.forward(input), @config.num_attention_heads), rotary)
        key = rotate(split(@key.forward(input), @config.num_key_value_heads), rotary)
        value = split(@value.forward(input), @config.num_key_value_heads)
        attended = Torch.scaled_dot_product_attention(query, expand(key), expand(value), mask)
        @output.forward(attended.transpose(1, 2).reshape([batch, length, width]))
      end

      private

      def split(input, heads)
        batch, length, = input.sizes
        input.reshape([batch, length, heads, @config.head_size]).transpose(1, 2)
      end

      def expand(input)
        repeats = @config.num_attention_heads / @config.num_key_value_heads
        repeats == 1 ? input : input.repeat_interleave(repeats, 1)
      end

      def rotate(input, rotary)
        cos, sin = rotary
        half = @config.head_size / 2
        turned = Torch.cat([input.narrow(-1, half, half).neg, input.narrow(-1, 0, half)], -1)
        (input * cos) + (turned * sin)
      end
    end

    # Blok dekodera: uwaga i sieć z normalizacją na wejściu.
    class DecoderLayer < Torch::Nn::Module
      def initialize(config)
        super('decoder_layer')
        @attention = register_module('self_attn', Attention.new(config))
        @feed_forward = register_module('mlp', FeedForward.new(config))
        @input_norm = register_module('input_layernorm', RMSNorm.new(config.hidden_size, config.rms_norm_eps))
        @output_norm = register_module('post_attention_layernorm',
                                       RMSNorm.new(config.hidden_size, config.rms_norm_eps))
        @dropout = register_module('dropout', Torch::Nn::DropoutImpl.new(p: config.residual_dropout))
      end

      def forward(input, rotary, mask)
        hidden = input + @dropout.forward(@attention.forward(@input_norm.forward(input), rotary, mask))
        hidden + @dropout.forward(@feed_forward.forward(@output_norm.forward(hidden)))
      end
    end

    # Lista bloków z nazwami "0", "1", ... jak nn.ModuleList.
    class LayerList < Torch::Nn::Module
      include Enumerable

      def initialize(layers)
        super('layers')
        @layers = layers.each_with_index.map { |layer, index| register_module(index.to_s, layer) }
      end

      def each(&)
        @layers.each(&)
      end
    end

    # Osadzenia, bloki dekodera i końcowa normalizacja. Wspólna część modeli z głowicami.
    class Backbone < Torch::Nn::Module
      def initialize(config)
        super('model')
        @config = config
        @embedding = register_module('embed_tokens', Torch::Nn::EmbeddingImpl.new(config.vocab_size,
                                                                                  config.hidden_size))
        layers = Array.new(config.num_hidden_layers) { DecoderLayer.new(config) }
        @layers = register_module('layers', LayerList.new(layers))
        @norm = register_module('norm', RMSNorm.new(config.hidden_size, config.rms_norm_eps))
      end

      attr_reader :embedding

      def forward(input_ids, attention_mask: nil, position_ids: nil)
        length = input_ids.size(1)
        positions = position_ids || Torch.arange(length, device: input_ids.device).unsqueeze(0)
        mask = AttentionMask.build(length, attention_mask: attention_mask, position_ids: position_ids,
                                           device: input_ids.device)
        rotary = rotary_embedding(positions)
        hidden = @layers.reduce(@embedding.forward(input_ids)) { |state, layer| layer.forward(state, rotary, mask) }
        @norm.forward(hidden)
      end

      private

      def rotary_embedding(positions)
        steps = Torch.arange(0, @config.head_size, 2, dtype: :float32, device: positions.device)
        frequencies = (steps * (-Math.log(@config.rope_theta) / @config.head_size)).exp
        angles = positions.to(dtype: :float32).unsqueeze(-1) * frequencies
        angles = Torch.cat([angles, angles], -1).unsqueeze(1)
        [angles.cos, angles.sin]
      end
    end

    # Warstwa liniowa bez wyrazu wolnego.
    def self.linear(input, output)
      Torch::Nn::LinearImpl.new(Torch::Nn::LinearOptions.new(input, output).bias(false))
    end
  end
end
