# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Położenie tokenów zakodowane obrotem (RoPE) i jego skalowanie dla długich tekstów, jak
    # modeling_rope_utils.py w Transformers. Częstotliwości są liczone w Float, a kąty zawsze w float32.
    class RotaryEmbedding
      # Wymagane pola rope_scaling dla każdego rodzaju.
      TYPES = {
        'default' => [], 'linear' => %i[factor], 'yarn' => %i[factor],
        'llama3' => %i[factor low_freq_factor high_freq_factor]
      }.freeze

      # Częstotliwości kolejnych par wymiarów i mnożnik cos i sin.
      attr_reader :frequencies, :attention_factor

      def initialize(config)
        @size = config.head_size
        @theta = config.rope_theta
        @scaling = config.rope_scaling || {}
        @original_length = @scaling[:original_max_position_embeddings] || config.max_position_embeddings
        @attention_factor = 1.0
        base = (0...@size).step(2).map { |index| @theta**-index.fdiv(@size) }
        @frequencies = scale(base)
      end

      # Zwraca [cos, sin] o kształcie [partia, 1, długość, rozmiar głowicy].
      def forward(positions, dtype)
        steps = Torch.tensor(frequencies, dtype: :float32, device: positions.device)
        angles = positions.to(dtype: :float32).unsqueeze(-1) * steps
        angles = Torch.cat([angles, angles], -1).unsqueeze(1)
        [angles.cos, angles.sin].map { |values| (values * attention_factor).to(dtype: dtype) }
      end

      private

      def scale(base)
        case @scaling.fetch(:rope_type, 'default')
        when 'linear' then base.map { |frequency| frequency / @scaling[:factor] }
        when 'llama3' then base.map { |frequency| llama3(frequency) }
        when 'yarn' then yarn(base)
        else base
        end
      end

      # Długie fale są dzielone przez factor, krótkie zostają, a między nimi wynik przechodzi płynnie.
      def llama3(frequency)
        factor, low, high = @scaling.values_at(:factor, :low_freq_factor, :high_freq_factor)
        cycles = @original_length * frequency / (2 * Math::PI)
        return frequency if cycles > high
        return frequency / factor if cycles < low

        smooth = (cycles - low).fdiv(high - low)
        ((1 - smooth) * frequency / factor) + (smooth * frequency)
      end

      def yarn(base)
        factor = @scaling[:factor].to_f
        @attention_factor = @scaling[:attention_factor] || yarn_attention(factor)
        low, high = yarn_range
        high += 0.001 if low == high
        base.each_with_index.map do |frequency, index|
          ramp = (index - low).fdiv(high - low).clamp(0.0, 1.0)
          (frequency / factor * ramp) + (frequency * (1 - ramp))
        end
      end

      def yarn_attention(factor)
        scales = @scaling.values_at(:mscale, :mscale_all_dim)
        return magnitude(factor, 1) unless scales.all? { |scale| scale && !scale.zero? }

        magnitude(factor, scales[0]) / magnitude(factor, scales[1])
      end

      def magnitude(factor, scale)
        factor <= 1 ? 1.0 : (0.1 * scale * Math.log(factor)) + 1.0
      end

      def yarn_range
        low = yarn_dimension(@scaling[:beta_fast] || 32)
        high = yarn_dimension(@scaling[:beta_slow] || 1)
        low, high = low.floor, high.ceil unless @scaling[:truncate] == false # rubocop:disable Style/ParallelAssignment
        [[low, 0].max, [high, @size - 1].min]
      end

      def yarn_dimension(rotations)
        @size * Math.log(@original_length / (rotations * 2 * Math::PI)) / (2 * Math.log(@theta))
      end
    end
  end
end
