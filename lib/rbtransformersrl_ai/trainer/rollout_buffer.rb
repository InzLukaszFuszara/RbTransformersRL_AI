# frozen_string_literal: true

module RbTransformersRLAI
  # Jedno generowanie na kilka partii treningowych. Ustawienia definiują generate_every, steps_per_generation,
  # prompts_per_generation, num_generations i num_generations_eval.
  module RolloutBuffer
    private

    def reset_state
      super
      @buffer = nil
    end

    # Liczba partii w epoce; niepełna grupa promptów na końcu jest pomijana.
    def steps_per_epoch
      batches_per_epoch.fdiv(args.gradient_accumulation_steps).ceil
    end

    def batches_per_epoch
      groups = train_dataset.size / args.prompts_per_generation
      raise ConfigurationError, "The train dataset must have at least #{args.prompts_per_generation} prompts" \
        if groups.zero?

      groups * args.generate_every
    end

    # Każda grupa promptów powtarza się w tylu kolejnych partiach, ile korzysta z tych samych odpowiedzi.
    def epoch_steps(epoch)
      groups = row_order(epoch).each_slice(args.prompts_per_generation)
      repeated = groups.flat_map { |group| [group] * args.generate_every }
      repeated.first(batches_per_epoch).each_slice(args.gradient_accumulation_steps).to_a
    end

    def evaluation_batches(dataset)
      unless (args.per_device_eval_batch_size % args.num_generations_eval).zero?
        raise ConfigurationError, 'per_device_eval_batch_size must be divisible by num_generations_eval'
      end

      (0...dataset.size).each_slice(args.per_device_eval_batch_size / args.num_generations_eval)
    end

    # W treningu zwraca kolejną część zapamiętanych odpowiedzi, a co generate_every partii tworzy nowe.
    def batch(dataset, indices)
      rows = indices.map { |index| dataset[index] }
      return generate(rows, args.num_generations_eval, args.seed + (@position || 0)) unless training?

      @position = finished_batches unless @buffer
      refill(rows)
      part = @position % args.steps_per_generation
      @position += 1
      @buffer[part]
    end

    def refill(rows)
      return unless @buffer.nil? || (@position % args.generate_every).zero?

      @buffer = @batches.split(generate(rows, args.num_generations, args.seed + @position), @position)
    end

    # Liczba partii przed bieżącym krokiem. Ostatni krok epoki może mieć ich mniej niż gradient_accumulation_steps.
    def finished_batches
      epochs, steps = global_step.divmod(steps_per_epoch)
      (epochs * batches_per_epoch) + (steps * args.gradient_accumulation_steps)
    end
  end
end
