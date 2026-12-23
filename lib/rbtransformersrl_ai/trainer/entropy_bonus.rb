# frozen_string_literal: true

module RbTransformersRLAI
  # Premia za entropię odpowiedzi w GRPOTrainer, ze stałą wagą albo z wagą dobieraną co krok optymalizatora.
  class EntropyBonus
    attr_reader :coef

    def initialize(args)
      @args = args
      @coef = args.entropy_coef
      @last_entropy = Float::INFINITY
      clear
    end

    def enabled?
      @args.use_adaptive_entropy || !@args.entropy_coef.zero?
    end

    # Średnia entropia tokenów z maski razy waga, do odjęcia od straty. track: czy doliczyć partię do bieżącego kroku?
    def call(entropies, mask, track:)
      total = (entropies * mask).sum
      count = mask.sum
      if track
        @total += total.item
        @count += count.item
      end
      total / count.clamp(1) * (active? ? coef : 0.0)
    end

    # Kończy krok optymalizatora i zmienia wagę według średniej entropii tego kroku.
    def step
      if @args.use_adaptive_entropy
        @last_entropy = @total / [@count, 1].max
        change = low? ? @args.entropy_coef_delta : -@args.entropy_coef_delta
        @coef = (coef + change).clamp(@args.entropy_coef_min, @args.entropy_coef_max)
      end
      clear
    end

    private

    def clear
      @total = 0.0
      @count = 0.0
    end

    def active?
      !@args.use_adaptive_entropy || low?
    end

    def low?
      @last_entropy <= @args.entropy_target
    end
  end
end
