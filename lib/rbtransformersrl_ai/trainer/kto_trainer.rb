# frozen_string_literal: true

module RbTransformersRLAI
  # Uczenie z pojedynczych ocen odpowiedzi, bez par (Kahneman-Tversky Optimization).
  #
  #   data = [{ prompt: 'Niebo jest', completion: ' niebieskie.', label: true },
  #           { prompt: 'Trawa jest', completion: ' czerwona.', label: false }]
  #   KTOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: data, args: KTOConfig.new).train
  #
  # Pary preferencji (chosen i rejected) zamienia na dwa wiersze z ocenami. Bez ref_model modelem odniesienia jest
  # zamrożona kopia modelu z chwili utworzenia trenera.
  class KTOTrainer < BaseTrainer
    include ReferenceModel
    include PrecomputedReference

    def initialize(args: KTOConfig.new, ref_model: nil, **options)
      tokenizer = options.fetch(:tokenizer)
      @preprocessor = KTOPreprocessor.new(tokenizer, args)
      @collator = KTOCollator.new(pad_token_id: tokenizer.pad_token_id, max_length: args.max_length,
                                  pad_to_multiple_of: args.pad_to_multiple_of)
      super(args: args, **options)
      check_balance
      prepare_reference(ref_model)
    end

    private

    # Zbiór treningowy jest przygotowywany pierwszy i tylko on jest mieszany.
    def prepare_dataset(dataset)
      @preprocessor.call(dataset, shuffle: args.shuffle_dataset && train_dataset.nil?)
    end

    def collate(rows)
      @collator.call(rows)
    end

    # Kolejność jest stała, bo wiersze jednej partii tworzą pary do oszacowania KL.
    def epoch_steps(_epoch)
      (0...train_dataset.size).each_slice(args.per_device_train_batch_size)
        .each_slice(args.gradient_accumulation_steps).to_a
    end

    # Zakres wag z równania (8) pracy o KTO.
    def check_balance
      good, bad = train_dataset.to_a.partition { |row| row[:label] }.map(&:length)
      ratio = ([good, 1].max * args.desirable_weight).fdiv([bad, 1].max * args.undesirable_weight)
      return if good == bad || ratio.round(2).between?(1.0, 1.33)

      warn "The dataset has #{good} desirable and #{bad} undesirable examples. Set desirable_weight or " \
           "undesirable_weight so that their weighted ratio (now #{ratio.round(2)}) is between 1 and 1.33"
    end

    def reference_columns(inputs)
      Torch::NoGradGuard.new do
        columns = { ref_logps: sequence_logps(token_scores(ref_model, inputs)) }
        columns[:ref_kl_logps] = other_logps(ref_model, inputs) if args.kl?
        columns
      end
    end

    def token_scores(source, inputs, prefix = '')
      ids, attention, completion = %w[input_ids attention_mask completion_mask].map do |name|
        inputs[:"#{prefix}#{name}"]
      end
      TokenScores.new(source.forward(ids, attention_mask: attention),
                      ids.masked_fill(completion.eq(0), IGNORE_INDEX))
    end

    def sequence_logps(scores)
      scores.log_probs.sum([1])
    end

    def other_logps(source, inputs)
      Torch::NoGradGuard.new { sequence_logps(token_scores(source, inputs, 'kl_')) }
    end

    def compute_loss(inputs, _num_items)
      references = inputs.key?(:ref_logps) ? inputs : reference_columns(inputs)
      divergence = args.kl? ? divergence(inputs, references) : 0.0
      metrics.add(kl: divergence)
      scores = token_scores(model, inputs)
      track_tokens(inputs[:attention_mask].sum.item)
      preference_loss(scores, sequence_logps(scores) - references[:ref_logps], inputs[:label], divergence)
    end

    # ratios: zmiana logarytmu prawdopodobieństwa odpowiedzi względem modelu odniesienia.
    def preference_loss(scores, ratios, label, divergence)
      record_rewards(scores, ratios.detach * args.beta, label)
      losses(ratios, label, divergence).mean
    end

    # Średnia zmiana prawdopodobieństwa niepasujących odpowiedzi, co najmniej 0.
    def divergence(inputs, references)
      [(other_logps(model, inputs) - references[:ref_kl_logps]).mean.item, 0.0].max
    end

    def losses(ratios, label, divergence)
      gain = (ratios - divergence) * args.beta
      Torch.where(label, gain.neg.sigmoid * args.desirable_weight, gain.sigmoid * args.undesirable_weight)
    end

    def record_rewards(scores, rewards, label)
      metrics.add(entropy: TensorUtils.masked_mean(scores.entropy, scores.mask))
      chosen = record_group('chosen', label, scores, rewards)
      rejected = record_group('rejected', ~label, scores, rewards)
      metrics.add('rewards/margins': chosen - rejected) if chosen && rejected
    end

    # Zwraca średnią nagrodę grupy albo nil, gdy partia nie ma jej odpowiedzi.
    def record_group(name, selected, scores, rewards)
      selected = selected.to(dtype: :float32)
      return if selected.sum.item.zero?

      logits = TensorUtils.masked_mean(scores.mean_logits, scores.mask * selected.unsqueeze(1))
      reward = TensorUtils.masked_mean(rewards, selected)
      metrics.add("rewards/#{name}": reward, "logits/#{name}": logits,
                  "logps/#{name}": TensorUtils.masked_mean(sequence_logps(scores).detach, selected))
      reward
    end
  end
end
