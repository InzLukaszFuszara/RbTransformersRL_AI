# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Klucze i wartości uwagi z poprzednich tokenów, aby nie liczyć ich ponownie dla każdego nowego.
    class KeyValueCache
      # Część należąca do jednego bloku.
      class Layer
        # Dopisuje nowe klucze i wartości i zwraca wszystkie.
        def update(key, value)
          @key = @key ? Torch.cat([@key, key], 2) : key
          @value = @value ? Torch.cat([@value, value], 2) : value
          [@key, @value]
        end

        # Liczba zapamiętanych tokenów.
        def length
          @key ? @key.size(2) : 0
        end
      end

      def initialize
        @layers = Hash.new { |layers, index| layers[index] = Layer.new }
      end

      def [](index)
        @layers[index]
      end

      def length
        self[0].length
      end
    end

    # Wybór następnego tokenu: kara za powtórzenia, temperatura, top_k, top_p i min_p w kolejności Transformers.
    class Sampling
      # temperature: 0 wybiera zawsze najbardziej prawdopodobny token. Wartości top_k: 0, top_p: 1.0 i min_p: nil
      # wyłączają filtry.
      def initialize(temperature: 1.0, top_k: 0, top_p: 1.0, min_p: nil, repetition_penalty: 1.0, generator: nil) # rubocop:disable Metrics/ParameterLists
        @temperature = temperature
        @top_k = top_k
        @top_p = top_p
        @min_p = min_p
        @repetition_penalty = repetition_penalty
        @generator = generator
        check
      end

      # Zwraca tablicę identyfikatorów dla logitów [partia, słownik]. seen: jak w filter.
      def call(logits, seen)
        filtered = filter(logits.to(dtype: :float32), seen)
        return TensorUtils.to_flat_ids(filtered.argmax(-1)) if @temperature.zero?

        # Losowanie na CPU działa tak samo dla każdego urządzenia modelu.
        probabilities = filtered.softmax(-1).to(device: 'cpu')
        TensorUtils.to_flat_ids(Torch.multinomial(probabilities, 1, false, generator: @generator))
      end

      # Logity z -Infinity dla odrzuconych tokenów. seen: tensor logiczny tokenów, które już wystąpiły.
      def filter(logits, seen = nil)
        logits = penalize(logits, seen) if seen && penalized?
        return logits if @temperature.zero?

        logits /= @temperature
        logits = keep_top_k(logits) if @top_k.positive?
        logits = keep_top_p(logits) if @top_p < 1.0
        @min_p ? keep_min_p(logits) : logits
      end

      private

      def check
        raise ArgumentError, 'temperature must not be negative' if @temperature.negative?
        raise ArgumentError, 'top_k must not be negative' if @top_k.negative?
        raise ArgumentError, 'top_p must be in (0.0, 1.0]' unless @top_p.positive? && @top_p <= 1.0

        check_ratios
      end

      def check_ratios
        raise ArgumentError, 'min_p must be in [0.0, 1.0]' if @min_p && !@min_p.between?(0.0, 1.0)
        raise ArgumentError, 'repetition_penalty must be positive' unless @repetition_penalty.positive?
      end

      def penalized?
        (@repetition_penalty - 1.0).nonzero?
      end

      def penalize(logits, seen)
        penalized = Torch.where(logits.lt(0), logits * @repetition_penalty, logits / @repetition_penalty)
        Torch.where(seen, penalized, logits)
      end

      def keep_top_k(logits)
        weakest = logits.topk([@top_k, logits.size(-1)].min, -1).first.narrow(-1, -1, 1)
        logits.masked_fill(logits.lt(weakest), -Float::INFINITY)
      end

      # Najmniejszy zbiór najbardziej prawdopodobnych tokenów o łącznym prawdopodobieństwie top_p.
      def keep_top_p(logits)
        sorted, order = logits.sort(-1, false)
        rejected = sorted.softmax(-1).cumsum(-1).le(1 - @top_p)
        rejected.narrow(-1, -1, 1).fill_(false)
        logits.masked_fill(rejected.scatter(-1, order, rejected), -Float::INFINITY)
      end

      # Odrzuca tokeny mniej prawdopodobne niż min_p razy najlepszy.
      def keep_min_p(logits)
        probabilities = logits.softmax(-1)
        logits.masked_fill(probabilities.lt(probabilities.amax([-1], true) * @min_p), -Float::INFINITY)
      end
    end

    # Generowanie partiami dla modelu z metodą forward(input_ids, attention_mask:, position_ids:, cache:,
    # logits_to_keep:).
    module Generation
      # Co tyle tokenów zwalnia pamięć wcześniejszych kopii kluczy i wartości.
      RELEASE_STEPS = 16
      private_constant :RELEASE_STEPS

      # Dopisuje tokeny do każdego promptu (tablice identyfikatorów, mogą mieć różne długości) i zwraca tablice nowych
      # identyfikatorów, każdą do pierwszego tokenu eos_token_id włącznie. eos_token_id: liczba, tablica albo nil.
      # Pozostałe argumenty jak w Sampling.new, z temperature: 0.
      def generate_batch(prompts, max_new_tokens:, eos_token_id: nil, temperature: 0, **options)
        raise ArgumentError, 'every prompt must have at least one token' if prompts.empty? || prompts.any?(&:empty?)

        sampling = Sampling.new(temperature: temperature, **options)
        Torch::NoGradGuard.new { extend_prompts(prompts, sampling, max_new_tokens, Array(eos_token_id)) }
      end

      # Jak generate_batch dla jednego promptu.
      def generate(prompt_ids, **options)
        generate_batch([prompt_ids], **options).first
      end

      private

      def extend_prompts(prompts, sampling, count, stops, cache = KeyValueCache.new)
        ids, mask = left_padded(prompts)
        seen = seen_tokens(ids, mask)
        generated = prompts.map { [] }
        count.times do |step|
          tokens = sampling.call(next_logits(ids, mask, cache), seen)
          break if append(generated, tokens, stops)

          ids = Torch.tensor(tokens, device: device).unsqueeze(1)
          mask = Torch.cat([mask, Torch.ones_like(ids)], 1)
          seen.scatter_(1, ids, true)
          release_memory(step)
        end
        generated
      end

      def release_memory(step)
        TensorUtils.release_memory if (step % RELEASE_STEPS).zero?
      end

      # Dopisuje tokeny do nieskończonych odpowiedzi. Zwraca prawdę, gdy wszystkie są skończone.
      def append(generated, tokens, stops)
        generated.zip(tokens) { |row, token| row << token unless stops.include?(row.last) }
        generated.all? { |row| stops.include?(row.last) }
      end

      # Uzupełnienie po lewej stronie, aby ostatnia kolumna była ostatnim tokenem każdego promptu.
      def left_padded(prompts)
        masks = prompts.map { |prompt| [1] * prompt.length }
        [prompts, masks].map { |rows| TensorUtils.pad(rows, padding_side: :left).to(device: device) }
      end

      def next_logits(ids, mask, cache)
        positions = (mask.cumsum(1) - 1).clamp(0).narrow(1, cache.length, ids.size(1))
        forward(ids, attention_mask: mask, position_ids: positions, cache: cache, logits_to_keep: 1).select(1, -1)
      end

      def seen_tokens(ids, mask)
        counts = Torch.zeros([ids.size(0), config.vocab_size], dtype: :int64, device: device)
        counts.scatter_add(1, ids, mask).gt(0)
      end
    end
  end
end
