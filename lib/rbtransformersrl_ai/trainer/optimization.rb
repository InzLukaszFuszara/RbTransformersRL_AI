# frozen_string_literal: true

module RbTransformersRLAI
  # Optymalizator AdamW z ograniczeniem normy gradientu i harmonogramem współczynnika uczenia.
  class Optimization
    # Optymalizator LibTorch i współczynnik uczenia ostatniego kroku.
    attr_reader :optimizer, :learning_rate

    def initialize(model, args, total_steps)
      @args = args
      @total_steps = total_steps
      @parameters = model.parameters.select(&:requires_grad)
      raise ConfigurationError, 'The model has no trainable parameters' if @parameters.empty?

      @optimizer = Torch::Optim::AdamW.new(groups, options(args.weight_decay))
    end

    # Zeruje gradienty, wykonuje blok liczący je i aktualizuje wagi. Zwraca wynik bloku i normę gradientu
    # sprzed ograniczenia (nil, gdy max_grad_norm: nil).
    def step(index)
      update_learning_rate(index)
      optimizer.zero_grad
      result = yield
      norm = Torch::Nn::Utils.clip_grad_norm_(@parameters, @args.max_grad_norm) if @args.max_grad_norm
      optimizer.step
      [result, norm]
    end

    private

    # Jak w Transformers weight_decay nie obejmuje norm i wyrazów wolnych.
    def groups
      decayed, plain = @parameters.partition { |parameter| parameter.dim > 1 }
      sized = [[decayed, @args.weight_decay], [plain, 0.0]].reject { |parameters, _| parameters.empty? }
      sized.map { |parameters, decay| Torch::Optim::OptimizerParamGroup.new(parameters, options(decay)) }
    end

    def options(decay)
      Torch::Optim::AdamWOptions.new(@args.learning_rate, betas: [@args.adam_beta1, @args.adam_beta2],
                                                          eps: @args.adam_epsilon, weight_decay: decay)
    end

    def update_learning_rate(index)
      factor = Schedules.factor(@args.lr_scheduler_type, index, warmup_steps: @args.warmup_steps,
                                                                total_steps: @total_steps)
      @learning_rate = @args.learning_rate * factor
      optimizer.param_groups.each { |group| group.options.lr = @learning_rate }
    end
  end
end
