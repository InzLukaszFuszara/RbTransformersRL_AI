# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia adaptera LoRA, nazwane jak w peft.LoraConfig.
  #
  #   LoraConfig.new(r: 16, lora_alpha: 32, target_modules: 'all-linear')
  class LoraConfig < Config
    ALL_LINEAR = 'all-linear'
    TASK_TYPES = [nil, 'CAUSAL_LM', 'SEQ_CLS'].freeze
    # Nazwy głowic, które PEFT dopisuje do modules_to_save przy SEQ_CLS. Model ma tylko jedną z nich.
    CLASSIFIER_HEADS = %w[classifier score pre_classifier].freeze
    # Opisowe pola pliku adapter_config.json, które nie zmieniają obliczeń.
    DESCRIPTIVE = %i[peft_type peft_version auto_mapping base_model_name_or_path revision inference_mode
                     init_lora_weights layers_pattern megatron_core qalora_group_size ensure_weight_tying].freeze
    # Wartości, przy których nieobsługiwane pole nic nie zmienia.
    NEUTRAL = [nil, false, 'none', {}, []].freeze
    private_constant :DESCRIPTIVE, :NEUTRAL

    option :r, 8
    option :lora_alpha, 8
    option :lora_dropout, 0.0
    # Nazwy warstw (pełne albo końcówki), wyrażenie regularne jako String lub 'all-linear': wszystkie poza lm_head.
    option :target_modules, %w[q_proj v_proj].freeze
    option :exclude_modules
    # Numery bloków, które dostają adapter; domyślnie wszystkie.
    option :layers_to_transform
    # Warstwy liniowe uczone w całości, np. ['score'].
    option :modules_to_save
    # Dzieli lora_alpha przez pierwiastek z r zamiast przez r.
    option :use_rslora, false
    # 'SEQ_CLS' uczy też w całości głowicę modelu nagrody.
    option :task_type

    # Wczytuje adapter_config.json zapisany przez PEFT.
    def self.load(path)
      values = JSON.parse(File.read(path, encoding: 'UTF-8'), symbolize_names: true)
      raise ConfigurationError, "Unsupported peft_type #{values[:peft_type]}" if values[:peft_type] != 'LORA'

      known, other = values.partition { |name, _| options.key?(name) }.map(&:to_h)
      unsupported = other.except(*DESCRIPTIVE).reject { |_, value| NEUTRAL.include?(value) }
      raise ConfigurationError, "Unsupported LoRA options: #{unsupported.keys.join(', ')}" unless unsupported.empty?

      new(**known)
    end

    # Zapisuje plik, który wczyta PEFT.
    def save(path)
      values = { peft_type: 'LORA', bias: 'none', inference_mode: true, base_model_name_or_path: nil, **to_h }
      File.write(path, JSON.pretty_generate(values))
    end

    # Mnożnik wyniku adaptera.
    def scaling
      lora_alpha.fdiv(use_rslora ? Math.sqrt(r) : r)
    end

    # Czy warstwa o pełnej nazwie path dostaje LoRA?
    def target?(path)
      return false if saved?(path) || (exclude_modules && matches?(exclude_modules, path))
      return !path.end_with?('lm_head') if target_modules == ALL_LINEAR

      matches?(target_modules, path) && transformed_layer?(path)
    end

    # Czy warstwa jest uczona w całości?
    def saved?(path)
      matches?(saved_modules, path)
    end

    # modules_to_save razem z głowicą wynikającą z task_type.
    def saved_modules
      Array(modules_to_save) | (task_type == 'SEQ_CLS' ? CLASSIFIER_HEADS : [])
    end

    private

    def validate
      require_positive(:r, :lora_alpha)
      require_one_of(:task_type, TASK_TYPES)
      raise ConfigurationError, 'lora_dropout must be at least 0 and less than 1' \
        unless lora_dropout >= 0 && lora_dropout < 1
      raise ConfigurationError, 'target_modules must not be empty' if target_modules.nil? || target_modules.empty?
    end

    def matches?(names, path)
      return path.match?(/\A(?:#{names})\z/) if names.is_a?(String)

      names.any? { |name| path == name.to_s || path.end_with?(".#{name}") }
    end

    # Numer bloku to pierwsza liczba w nazwie. Wyrażenie regularne samo wybiera bloki.
    def transformed_layer?(path)
      return true if layers_to_transform.nil? || target_modules.is_a?(String)

      Array(layers_to_transform).include?(path[/\.(\d+)\./, 1]&.to_i)
    end
  end
end
