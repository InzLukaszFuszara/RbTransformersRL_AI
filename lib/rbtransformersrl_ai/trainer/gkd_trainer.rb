# frozen_string_literal: true

module RbTransformersRLAI
  # Uogólniona destylacja (Generalized Knowledge Distillation): część partii ma odpowiedzi ucznia, a pozostałe
  # odpowiedzi ze zbioru albo, z seq_kd, nauczyciela.
  #
  # Zbiór ma kolumny prompt i completion albo messages, w której odpowiedzią jest ostatnia wiadomość.
  class GKDTrainer < BaseTrainer
    include Teacher

    def initialize(teacher_model:, args: GKDConfig.new, **options)
      super(args: args, **options)
      prepare_teacher(teacher_model)
      @collator = SFTCollator.new(pad_token_id: tokenizer.pad_token_id, padding_free: false,
                                  pad_to_multiple_of: args.pad_to_multiple_of)
    end

    private

    def prepare_dataset(dataset)
      dataset = dataset.transform { |row| split_messages(row) } if dataset.column?(:messages)
      raise ConfigurationError, 'GKDTrainer requires prompt and completion or messages columns' \
        unless dataset.column?(:prompt) && dataset.column?(:completion)

      @stop_ids ||= Rollout.stop_ids(model, tokenizer, chat: dataset[0][:prompt].is_a?(Array))
      dataset.transform { |row| tokenize(row) }.filter_rows { |row| row[:prompt_ids].length < args.max_length }
    end

    def row_order(epoch)
      args.shuffle_dataset ? super : (0...train_dataset.size).to_a
    end

    def split_messages(row)
      row.except(:messages).merge(prompt: row[:messages][0...-1], completion: row[:messages].last(1))
    end

    def tokenize(row)
      prompt, completion = row.fetch_values(:prompt, :completion)
      completion = DataUtils.ensure_suffix(completion, tokenizer.eos_token) if prompt.is_a?(String)
      options = DataUtils.chat_options(row, **(args.chat_template_kwargs || {}))
      length, (ids,) = DataUtils.tokenize_continuations(tokenizer, prompt, [completion], **options)
      { prompt_ids: ids.first(length), completion_ids: ids.drop(length) }
    end

    def batch(dataset, indices)
      rows = indices.map { |index| dataset[index] }
      # Ewaluacja używa odpowiedzi ze zbioru.
      rows = answered(rows, Random.new((args.seed * 1_000_003) + (global_step * 1009) + indices.first)) if training?
      collate(rows).transform_values { |tensor| tensor.to(device: args.device) }
    end

    # Wiersze z odpowiedziami, na których uczy się ta partia.
    def answered(rows, random)
      writer = if random.rand <= args.lmbda then model
               elsif args.seq_kd then teacher_model
               end
      return rows unless writer

      prompts = rows.map { |row| row[:prompt_ids] }
      answers = writer.generate_batch(prompts, max_new_tokens: args.max_completion_length, eos_token_id: @stop_ids,
                                               **args.sampling, generator: Torch::Generator.new(random.rand(2**31)))
      prompts.zip(answers).map { |prompt, answer| { prompt_ids: prompt, completion_ids: answer } }
    end

    def collate(rows)
      @collator.call(rows.map do |row|
        labels = ([IGNORE_INDEX] * row[:prompt_ids].length) + row[:completion_ids]
        { input_ids: (row[:prompt_ids] + row[:completion_ids]).first(args.max_length),
          labels: labels.first(args.max_length) }
      end)
    end

    def count_items(inputs)
      inputs.sum { |batch| learned(batch).sum.item }
    end

    def learned(inputs)
      inputs[:labels].narrow(1, 1, inputs[:labels].size(1) - 1).ne(IGNORE_INDEX)
    end

    def compute_loss(inputs, num_items)
      track_tokens(inputs[:attention_mask].sum.item)
      distillation_loss(learned(inputs), num_items) do |source|
        logits = source.forward(inputs[:input_ids], attention_mask: inputs[:attention_mask])
        logits.narrow(1, 0, logits.size(1) - 1)
      end
    end
  end
end
