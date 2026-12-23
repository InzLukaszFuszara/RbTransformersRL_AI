# frozen_string_literal: true

module RbTransformersRLAI
  class CLI
    # Ustawienia danych i uruchomienia, wspólne dla poleceń treningu.
    class ScriptOptions < Config
      REPORTS = %w[jsonl csv].freeze

      # Plik lub katalog zbioru, patrz Dataset.load.
      option :dataset_name
      option :dataset_train_split, 'train'
      option :dataset_test_split, 'test'
      # Lista zbiorów do połączenia zamiast dataset_name, patrz Dataset.mixture. Tylko w pliku YAML.
      option :datasets
      # Wydziela zbiór testowy z treningowego: udział albo liczba wierszy.
      option :test_split_size
      option :resume_from_checkpoint
      # Dzienniki zapisywane w output_dir: jsonl, csv albo none.
      option :report_to, %w[jsonl].freeze
      # Pliki Ruby wczytywane przed treningiem, np. z własnymi funkcjami nagrody.
      option :require, [].freeze

      private

      def validate
        raise ConfigurationError, 'Set dataset_name or datasets' unless dataset_name || datasets

        @report_to = Array(report_to) - ['none']
        unknown = report_to - REPORTS
        raise ConfigurationError, "Unknown report_to: #{unknown.join(', ')}" if unknown.any?
      end
    end

    # Model i adapter LoRA. Wartości domyślne LoRA jak w poleceniach TRL.
    class ModelOptions < Config
      option :model_name_or_path
      option :dtype, 'float32'
      option :use_peft, false
      option :lora_r, 16
      option :lora_alpha, 32
      option :lora_dropout, 0.05
      option :lora_target_modules, %w[q_proj v_proj].freeze
      option :lora_modules_to_save, [].freeze
      # Domyślnie SEQ_CLS w poleceniu reward i CAUSAL_LM w pozostałych.
      option :lora_task_type
      option :use_rslora, false

      # LoraConfig albo nil bez use_peft.
      def peft_config(default_task)
        return unless use_peft

        modules = lora_target_modules == [LoraConfig::ALL_LINEAR] ? LoraConfig::ALL_LINEAR : lora_target_modules
        LoraConfig.new(r: lora_r, lora_alpha: lora_alpha, lora_dropout: lora_dropout, target_modules: modules,
                       modules_to_save: lora_modules_to_save, use_rslora: use_rslora,
                       task_type: lora_task_type || default_task)
      end

      private

      def validate
        raise ConfigurationError, 'Set model_name_or_path' unless model_name_or_path
      end
    end

    # Nagrody w poleceniach grpo i rloo.
    class RewardOptions < Config
      # Nazwy metod modułu Rewards albo stałe i metody z plików require, np. MojeNagrody.dlugosc.
      option :reward_funcs, [].freeze
      # Katalog modelu nagrody.
      option :reward_model_name_or_path
    end

    # Nauczyciel w poleceniu distillation.
    class TeacherOptions < Config
      option :teacher_model_name_or_path

      private

      def validate
        raise ConfigurationError, 'Set teacher_model_name_or_path' unless teacher_model_name_or_path
      end
    end
  end
end
