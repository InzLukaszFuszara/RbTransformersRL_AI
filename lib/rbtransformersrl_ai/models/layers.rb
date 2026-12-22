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
        # Kwadraty w float16 łatwo przekraczają zakres typu.
        wide = input.to(dtype: :float32)
        @weight * (wide * (wide.square.mean([-1], true) + @eps).rsqrt).to(dtype: input.scalar_type)
      end
    end

    # Sieć SwiGLU.
    class FeedForward < Torch::Nn::Module
      def initialize(config)
        super('mlp')
        sizes = [config.hidden_size, config.intermediate_size]
        bias = config.mlp_bias
        @gate = register_module('gate_proj', Models.linear(*sizes, bias: bias))
        @up = register_module('up_proj', Models.linear(*sizes, bias: bias))
        @down = register_module('down_proj', Models.linear(*sizes.reverse, bias: bias))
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
        register_projections(config)
        # Warstwa przechowuje tylko tryb: prawdopodobieństwo dostaje scaled_dot_product_attention.
        @dropout = register_module('attention_dropout', Torch::Nn::DropoutImpl.new(p: config.attention_dropout))
        return unless config.query_key_norm?

        @query_norm = register_module('q_norm', RMSNorm.new(config.head_size, config.rms_norm_eps))
        @key_norm = register_module('k_norm', RMSNorm.new(config.head_size, config.rms_norm_eps))
      end

      # rotary: para [cos, sin], mask: tensor logiczny (prawda oznacza widoczny token).
      # cache: KeyValueCache::Layer przy generowaniu.
      def forward(input, rotary, mask, cache = nil)
        batch, length, = input.sizes
        query = rotate(split(@query.forward(input), @config.num_attention_heads, @query_norm), rotary)
        key = rotate(split(@key.forward(input), @config.num_key_value_heads, @key_norm), rotary)
        value = split(@value.forward(input), @config.num_key_value_heads)
        key, value = cache.update(key, value) if cache
        @output.forward(attend(query, key, value, mask).transpose(1, 2).reshape([batch, length, -1]))
      end

      private

      def attend(query, key, value, mask)
        dropout = @dropout.is_training ? @config.attention_dropout : 0.0
        Torch.scaled_dot_product_attention(query, expand(key), expand(value), mask, dropout)
      end

      def register_projections(config)
        width = config.hidden_size
        full = config.head_size * config.num_attention_heads
        shared = config.head_size * config.num_key_value_heads
        @query = register_module('q_proj', Models.linear(width, full, bias: config.input_bias?))
        @key = register_module('k_proj', Models.linear(width, shared, bias: config.input_bias?))
        @value = register_module('v_proj', Models.linear(width, shared, bias: config.input_bias?))
        @output = register_module('o_proj', Models.linear(full, width, bias: config.output_bias?))
      end

      def split(input, heads, norm = nil)
        batch, length, = input.sizes
        parts = input.reshape([batch, length, heads, @config.head_size])
        parts = norm.forward(parts) if norm
        parts.transpose(1, 2)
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

      def forward(input, rotary, mask, cache = nil)
        hidden = input + @dropout.forward(@attention.forward(@input_norm.forward(input), rotary, mask, cache))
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
        @rotary = RotaryEmbedding.new(config)
        @embedding = register_module('embed_tokens', Torch::Nn::EmbeddingImpl.new(config.vocab_size,
                                                                                  config.hidden_size))
        layers = Array.new(config.num_hidden_layers) { DecoderLayer.new(config) }
        @layers = register_module('layers', LayerList.new(layers))
        @norm = register_module('norm', RMSNorm.new(config.hidden_size, config.rms_norm_eps))
      end

      attr_reader :embedding
      # Czy w czasie treningu liczyć bloki ponownie w backward zamiast przechowywać ich wyniki?
      attr_accessor :gradient_checkpointing

      def forward(input_ids, attention_mask: nil, position_ids: nil, cache: nil)
        length = input_ids.size(1)
        past = cache&.length || 0
        positions = position_ids || Torch.arange(past, past + length, device: input_ids.device).unsqueeze(0)
        mask = AttentionMask.build(length, past: past, attention_mask: attention_mask, position_ids: position_ids,
                                           device: input_ids.device)
        hidden = @embedding.forward(input_ids)
        rotary = @rotary.forward(positions, hidden.scalar_type)
        @layers.each_with_index { |layer, index| hidden = run(layer, hidden, rotary, mask, cache && cache[index]) }
        @norm.forward(hidden)
      end

      private

      def run(layer, hidden, rotary, mask, cache)
        return layer.forward(hidden, rotary, mask, cache) \
          unless gradient_checkpointing && is_training && Torch::C10::GradMode.is_enabled

        GradientCheckpointing.run(layer, hidden, rotary, mask)
      end
    end

    # Warstwa liniowa.
    def self.linear(input, output, bias: false)
      Torch::Nn::LinearImpl.new(Torch::Nn::LinearOptions.new(input, output).bias(bias))
    end
  end
end
