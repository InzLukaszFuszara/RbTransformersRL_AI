# frozen_string_literal: true

module RbTransformersRLAI
  class CLI
    # Znajduje funkcję nagrody po nazwie: metodę modułu Rewards, stałą albo metodę stałej, np. MojeNagrody.dlugosc.
    module RewardLookup
      # Metody zwracające funkcję nagrody, z parametrami jak w poleceniach TRL.
      FACTORIES = {
        'get_soft_overlong_punishment' => { max_completion_len: 1280, soft_punish_cache: 256 },
        'get_repetition_penalty_reward' => {}
      }.freeze
      private_constant :FACTORIES

      def self.call(name)
        return Rewards.public_send(name, **FACTORIES[name]) if FACTORIES.key?(name)
        raise ConfigurationError, "#{name} needs arguments. Call it in a file loaded with --require" \
          if name.start_with?('get_')

        constant, method = name.match?(/\A[A-Z]/) ? name.split('.', 2) : ['RbTransformersRLAI::Rewards', name]
        owner = Object.const_get(constant)
        method ? owner.method(method) : owner
      rescue NameError
        raise ConfigurationError, "Unknown reward function #{name}"
      end
    end
  end
end
