# frozen_string_literal: true

module RbTransformersRLAI
  # Dostrajanie nadzorowane (Supervised Fine-Tuning).
  #
  #   trainer = SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: [{ text: 'Ala ma kota' }],
  #                            args: SFTConfig.new(max_steps: 10))
  #   trainer.train
  #
  # Zbiór ma kolumnę text, messages, prompt i completion albo gotowe input_ids.
  class SFTTrainer < BaseTrainer
    # formatting_func: zamienia wiersz na tekst, gdy zbiór ma inne kolumny.
    def initialize(args: SFTConfig.new, formatting_func: nil, **options)
      tokenizer = options.fetch(:tokenizer)
      @preprocessor = SFTPreprocessor.new(tokenizer, args, formatting_func: formatting_func)
      @collator = SFTCollator.new(pad_token_id: tokenizer.pad_token_id, padding_free: args.padding_free,
                                  pad_to_multiple_of: args.pad_to_multiple_of)
      super(args: args, **options)
    end

    private

    def prepare_dataset(dataset)
      # Najpierw przygotowywany jest zbiór treningowy.
      packing = train_dataset.nil? || args.eval_packing.nil? ? args.packing : args.eval_packing
      @preprocessor.call(dataset, packing: packing)
    end

    def collate(rows)
      @collator.call(rows)
    end

    # Liczba przewidywanych tokenów we wszystkich partiach kroku.
    def count_items(inputs)
      inputs.sum { |batch| batch[:labels].narrow(1, 1, batch[:labels].size(1) - 1).ne(IGNORE_INDEX).sum.item }
    end

    def compute_loss(inputs, num_items)
      logits = model.forward(inputs[:input_ids], **inputs.slice(:attention_mask, :position_ids))
      scores = TokenScores.new(logits, inputs[:labels])
      record(scores, inputs)
      token_loss = scores.log_probs.neg
      token_loss *= scores.log_probs.detach.exp if args.loss_type == :dft
      token_loss.sum / [num_items || scores.mask.sum.item, 1].max
    end

    def record(scores, inputs)
      metrics.add(entropy: TensorUtils.masked_mean(scores.entropy, scores.mask),
                  mean_token_accuracy: TensorUtils.masked_mean(scores.top1, scores.mask))
      track_tokens(inputs[:attention_mask] ? inputs[:attention_mask].sum.item : inputs[:input_ids].numel)
    end
  end
end
