# frozen_string_literal: true

module RbTransformersRLAI
  # Średnia krocząca wag z poprawką obciążenia (Bias-Corrected Exponential Moving Average). Po treningu zapisuje
  # uśredniony model w podkatalogu bema katalogu output_dir. Wznowiony trening liczy średnią od nowa, a adaptery LoRA
  # nie są obsługiwane.
  #
  #   ema = (1 - b) * ema + b * wagi,  bema = ema + a * (wagi - wagi początkowe)
  #   b = (lag + multiplier * krok)^(-ema_power),  a = (lag + multiplier * krok)^(-bias_power)
  class BEMACallback < Callback
    OPTIONS = { update_freq: 400, ema_power: 0.5, bias_power: 0.2, lag: 10, update_after: 0, multiplier: 1.0,
                min_ema_multiplier: 0.0, device: 'cpu' }.freeze
    private_constant :OPTIONS

    # Model z uśrednionymi wagami; dostępny od początku treningu.
    attr_reader :running_model

    def initialize(**options)
      super()
      unknown = options.keys - OPTIONS.keys
      raise ConfigurationError, "Unknown options: #{unknown.join(', ')}" if unknown.any?

      @options = OPTIONS.merge(options)
    end

    def on_train_begin(trainer)
      @running_model = Models.create_reference_model(trainer.model)
      @running_model.to(@options[:device])
      snapshot(trainer.model)
    end

    def on_step_end(trainer)
      steps = trainer.global_step - @options[:update_after]
      return if steps.negative?
      return snapshot(trainer.model) if steps.zero?

      update(trainer.global_step) if (steps % @options[:update_freq]).zero?
    end

    def on_train_end(trainer)
      running_model.save_pretrained(File.join(trainer.args.output_dir, 'bema'))
    end

    private

    def snapshot(model)
      @weights = Models.named(model).select { |_, weight| weight.requires_grad }
      @initial = @weights.transform_values { |weight| copy(weight) }
      @average = @initial.transform_values(&:clone)
    end

    def copy(weight)
      weight.detach.to(device: @options[:device]).clone
    end

    # Udziały bieżących wag: w średniej i w poprawce obciążenia.
    def shares(step)
      age = @options[:lag] + (@options[:multiplier] * step)
      [[age**-@options[:ema_power], @options[:min_ema_multiplier]].max, age**-@options[:bias_power]]
    end

    def update(step)
      share, correction = shares(step)
      Torch::NoGradGuard.new do
        Models.named(running_model).slice(*@weights.keys).each do |name, target|
          current = copy(@weights[name])
          average = @average[name].lerp_(current, share)
          target.copy_(average + ((current - @initial[name]) * correction))
        end
      end
    end
  end
end
