# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Zamiana config.json z Transformers na opcje TransformerConfig i z powrotem.
    module HuggingFaceConfig
      REQUIRED = %i[vocab_size hidden_size intermediate_size num_hidden_layers num_attention_heads].freeze
      COPIED = (REQUIRED + %i[num_key_value_heads head_dim max_position_embeddings rms_norm_eps initializer_range
                              tie_word_embeddings attention_bias mlp_bias attention_dropout residual_dropout
                              bos_token_id eos_token_id pad_token_id]).freeze
      ARCHITECTURES = { 'llama' => 'Llama', 'qwen2' => 'Qwen2', 'qwen3' => 'Qwen3' }.freeze
      # Wartość domyślna head_dim w Transformers, gdy plik jej nie podaje.
      QWEN3_HEAD_DIM = 128

      module_function

      # Zwraca opcje TransformerConfig. Ustawienia zmieniające wynik, których gem nie zna, zgłaszają błąd.
      def parse(file)
        missing = REQUIRED.reject { |name| file[name] }
        raise ConfigurationError, "Missing in the model config: #{missing.join(', ')}" unless missing.empty?

        check(file)
        options = file.slice(*COPIED).compact
        options[:model_type] = file.fetch(:model_type, 'llama')
        options[:head_dim] ||= QWEN3_HEAD_DIM if options[:model_type] == 'qwen3'
        options.merge(rope(file))
      end

      # Zwraca Hash config.json dla modelu z głowicą head ('ForCausalLM' lub 'ForSequenceClassification').
      def dump(config, head:, dtype:)
        rope = { rope_type: 'default', **(config.rope_scaling || {}), rope_theta: config.rope_theta }
        file = {
          architectures: ["#{ARCHITECTURES.fetch(config.model_type)}#{head}"], model_type: config.model_type,
          **config.to_h.slice(*COPIED), head_dim: config.head_size, hidden_act: 'silu', dtype: dtype.to_s,
          rope_parameters: rope, rope_theta: config.rope_theta, rope_scaling: config.rope_scaling
        }
        file.merge!(id2label: { 0 => 'LABEL_0' }, label2id: { 'LABEL_0' => 0 }) if head == 'ForSequenceClassification'
        file
      end

      # Nowsze pliki mają rope_parameters, starsze rope_theta i rope_scaling.
      def rope(file)
        fields = file[:rope_parameters] || file[:rope_scaling] || {}
        theta = fields[:rope_theta] || file[:rope_theta]
        type = fields[:rope_type] || fields[:type] || 'default'
        scaling = fields.except(:rope_theta, :type).merge(rope_type: type) unless type == 'default'
        { rope_theta: theta, rope_scaling: scaling }.compact
      end

      def check(file)
        unsupported = {
          hidden_act: ![nil, 'silu', 'swish'].include?(file[:hidden_act]),
          use_sliding_window: file[:use_sliding_window],
          layer_types: file[:layer_types]&.any? { |type| type != 'full_attention' },
          quantization_config: file[:quantization_config],
          partial_rotary_factor: ![nil, 1].include?(partial_rotary(file))
        }.select { |_, wrong| wrong }.keys
        return if unsupported.empty?

        raise ConfigurationError, "Unsupported settings in the model config: #{unsupported.join(', ')}"
      end

      def partial_rotary(file)
        file[:partial_rotary_factor] || file.dig(:rope_parameters, :partial_rotary_factor)
      end
      private_class_method :rope, :check, :partial_rotary
    end
  end
end
