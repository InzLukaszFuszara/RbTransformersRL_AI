# frozen_string_literal: true

module RbTransformersRLAI
  # Wspólna część GRPOTrainer i RLOOTrainer: ocenia odpowiedzi modelu i dzieli je na partie. Podklasa definiuje:
  #
  # * advantages(scores, count, tensors) — Advantages::Result dla nagród odpowiedzi, po count na prompt,
  # * compute_loss(inputs, num_items) — strata partii odpowiedzi.
  #
  # Argumenty funkcji nagrody opisuje Rewarded.
  class RolloutTrainer < GenerativeTrainer
    include RolloutBuffer
    include Rewarded
    include ReferenceModel

    # reward_funcs: funkcja, SequenceClassifier, tablica albo Hash nazwa => funkcja.
    # reward_tokenizers: tokenizery modeli nagrody. rollout_func: patrz GenerativeTrainer.
    def initialize(reward_funcs:, args:, ref_model: nil, reward_tokenizers: nil, **options)
      prepare_rewards(reward_funcs, args, options.fetch(:tokenizer), reward_tokenizers)
      super(args: args, **options)
      prepare_reference(ref_model) unless args.beta.zero?
    end

    private

    def skipped?(ids)
      args.mask_truncated_completions && @rollout.truncated?(ids)
    end

    def completion_tensors(rows, rollout, count, tensors)
      references = reference_values(tensors)
      scores = reward_scores(rows, rollout)
      result = advantages(scores, count, tensors.merge(references))
      record_rewards(scores, result)
      @completions = remember(rows, rollout, scores, result)
      { **references,
        advantages: Torch.tensor(result.advantages, dtype: :float32, device: args.device).unsqueeze(1) }
    end

    # Prawdopodobieństwa sprzed treningu na tych odpowiedziach i prawdopodobieństwa modelu odniesienia.
    def reference_values(tensors)
      values = {}
      Torch::NoGradGuard.new do
        values[:old_logps] = batched_logps(model, tensors) if needs_old_logps?
        values[:ref_logps] = batched_logps(ref_model, tensors) if ref_model
      end
      values
    end

    # Bez zmiany wag między generowaniem a stratą iloraz prawdopodobieństw wynosi 1 i nie trzeba go liczyć osobno.
    def needs_old_logps?
      training? && !(args.gradient_accumulation_steps % args.generate_every).zero?
    end
  end
end
