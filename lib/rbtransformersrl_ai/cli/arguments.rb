# frozen_string_literal: true

require 'did_you_mean'

module RbTransformersRLAI
  class CLI
    # Zamienia argumenty polecenia i plik YAML na obiekty ustawień.
    #
    # Wartość po nazwie opcji może się powtarzać (--reward_weights 0.3 1.5), sama nazwa włącza opcję, a no_ przed nazwą
    # ją wyłącza. Klucz env w pliku YAML ustawia zmienne środowiska.
    class Arguments
      # Opcje bez wartości domyślnej, które są listami.
      LISTS = %i[reward_weights loss_weights reward_clip_range].freeze
      # Opcje bez wartości domyślnej, których tekstu nie wolno zamieniać na liczbę.
      TEXTS = /_name|_path|resume_from_checkpoint|_task_type/
      CONSTANTS = { 'true' => true, 'false' => false, 'null' => nil, 'none' => nil }.freeze
      private_constant :LISTS, :TEXTS, :CONSTANTS

      # configs: klasy ustawień o rozłącznych nazwach opcji.
      def initialize(configs)
        @configs = configs
        @defaults = configs.map(&:options).reduce(:merge)
      end

      # Zwraca Hash klasa => ustawienia. Argumenty polecenia mają pierwszeństwo przed plikiem --config.
      def parse(argv)
        given = command_line(argv)
        file = given.delete(:config)
        values = { **(file ? from_file(file.last) : {}), **given.to_h do |name, texts|
          [name, from_texts(name, texts)]
        end }
        @configs.to_h { |config| [config, config.new(**values.slice(*config.options.keys))] }
      end

      # Lista opcji z wartościami domyślnymi.
      def help
        @defaults.map do |name, default|
          text = Array(default).join(' ')
          text.empty? ? "  --#{name}" : "  --#{name} (default: #{text})"
        end.join("\n")
      end

      private

      # Hash nazwa => lista tekstów. Ujemna liczba nie jest nazwą opcji.
      def command_line(argv)
        given = {}
        name = nil
        argv.flat_map { |text| text.start_with?('--') ? text.split('=', 2) : [text] }.each do |text|
          next name = add_option(text.delete_prefix('--').tr('-', '_').to_sym, given) if text.start_with?('--')
          raise ConfigurationError, "Unexpected argument #{text}" unless name

          given[name] << text
        end
        given
      end

      # Dopisuje nową opcję do given i zwraca jej nazwę.
      def add_option(name, given)
        positive = name.to_s.delete_prefix('no_').to_sym
        if !@defaults.key?(name) && [true, false].include?(@defaults[positive])
          given[positive] = ['false']
          return positive
        end

        known(name) unless name == :config
        given[name] = []
        name
      end

      def from_file(path)
        values = YAML.safe_load_file(path, aliases: true)
        raise ConfigurationError, "#{path} must contain a YAML mapping" unless values.is_a?(Hash)

        (values.delete('env') || {}).each { |name, value| ENV[name] = value.to_s }
        values.to_h { |name, value| [known(name.to_sym), from_yaml(name.to_sym, value)] }
      end

      def known(name)
        return name if @defaults.key?(name)

        similar = DidYouMean::SpellChecker.new(dictionary: @defaults.keys).correct(name).first
        raise ConfigurationError, "Unknown option #{name}#{". Did you mean #{similar}?" if similar}"
      end

      def from_yaml(name, value)
        value = case value
                when Array then value.map { |item| item.is_a?(String) ? scalar(name, item) : Dataset.symbolize(item) }
                when String then scalar(name, value)
                else Dataset.symbolize(value)
                end
        list?(name) && !value.nil? ? Array(value) : value
      end

      def from_texts(name, texts)
        return texts.map { |text| scalar(name, text) } if list?(name) && texts.any?
        raise ConfigurationError, "Option #{name} takes one value, got #{texts.join(' ')}" if texts.length > 1
        return scalar(name, texts.first) if texts.any?
        return true if [true, false].include?(@defaults[name])

        raise ConfigurationError, "Option #{name} requires a value"
      end

      def list?(name)
        LISTS.include?(name) || @defaults[name].is_a?(Array)
      end

      # Psych nie uznaje 1e-5 za liczbę, więc także teksty z YAML przechodzą tę zamianę.
      def scalar(name, text)
        return text if text?(name)
        return CONSTANTS[text.downcase] if CONSTANTS.key?(text.downcase)

        case text
        when /\A[-+]?\d+\z/ then text.to_i
        when /\A[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?\z/i then text.to_f
        when /\A\{.*\}\z/m then JSON.parse(text, symbolize_names: true)
        else text
        end
      end

      def text?(name)
        default = @defaults[name]
        Array(default).first.is_a?(String) || (default.is_a?(Array) && default.empty?) || name.match?(TEXTS)
      end
    end
  end
end
