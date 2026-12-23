# frozen_string_literal: true

require 'json'

module RbTransformersRLAI
  # Obiekt ustawień z wartościami domyślnymi dziedziczonymi przez podklasy.
  #
  #   class MyConfig < Config
  #     option :beta, 0.1
  #   end
  #   MyConfig.new(beta: 0.2).beta # => 0.2
  class Config
    class << self
      # Deklaruje opcję z wartością domyślną. Ponowna deklaracja w podklasie zmienia tę wartość.
      def option(name, default = nil)
        own_options[name] = default
        attr_reader name
      end

      # Hash wszystkich opcji i wartości domyślnych.
      def options
        superclass.respond_to?(:options) ? superclass.options.merge(own_options) : own_options.dup
      end

      # Wczytuje ustawienia zapisane przez save.
      def load(path)
        new(**JSON.parse(File.read(path, encoding: 'UTF-8'), symbolize_names: true))
      end

      private

      def own_options
        @own_options ||= {}
      end
    end

    def initialize(**values)
      known = self.class.options
      unknown = values.keys - known.keys
      raise ConfigurationError, "Unknown options: #{unknown.join(', ')}" unless unknown.empty?

      known.merge(values).each { |name, value| instance_variable_set(:"@#{name}", value) }
      validate
    end

    # Hash wszystkich opcji.
    def to_h
      self.class.options.keys.to_h { |name| [name, public_send(name)] }
    end

    # Zapisuje ustawienia jako JSON.
    def save(path)
      File.write(path, JSON.pretty_generate(to_h))
    end

    private

    # Podklasy sprawdzają tu wartości i wywołują super.
    def validate; end

    def require_positive(*names)
      names.each do |name|
        value = public_send(name)
        raise ConfigurationError, "#{name} must be positive, got #{value}" unless value.nil? || value.positive?
      end
    end

    def require_one_of(name, allowed)
      value = public_send(name)
      return if allowed.include?(value)

      raise ConfigurationError, "Unknown #{name}: #{value.inspect}. Expected one of #{allowed.join(', ')}"
    end
  end
end
