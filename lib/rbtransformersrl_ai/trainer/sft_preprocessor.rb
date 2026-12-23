# frozen_string_literal: true

module RbTransformersRLAI
  # Przygotowuje zbiór dla SFT: format rozmowy, tokenizacja, etykiety, ucinanie i pakowanie.
  class SFTPreprocessor
    # formatting_func: opcjonalny blok zamieniający wiersz na tekst.
    def initialize(tokenizer, args, formatting_func: nil)
      @tokenizer = tokenizer
      @args = args
      @formatting_func = formatting_func
    end

    # Zwraca zbiór z kolumnami input_ids i labels, a po pakowaniu bfd także seq_lengths.
    def call(dataset, packing: @args.packing)
      return dataset if dataset.empty?

      dataset = dataset.transform { |row| tokenize(standardize(row)) } unless dataset.column?(:input_ids)
      dataset = dataset.transform { |row| build_labels(row) }
      return pack(dataset) if packing

      shuffle(@args.max_length ? truncate(dataset) : dataset)
    end

    private

    # Losowa kolejność przed pakowaniem miesza sekwencje w wierszach, a po pakowaniu same wiersze.
    def pack(dataset)
      shuffle(Packing.pack_dataset(shuffle(dataset), @args.max_length, strategy: @args.packing_strategy))
    end

    def shuffle(dataset)
      @args.shuffle_dataset ? dataset.shuffle(seed: @args.seed) : dataset
    end

    def standardize(row)
      return { @args.dataset_text_field => @formatting_func.call(row) } if @formatting_func

      DataUtils.conversational_from_value?(row) ? DataUtils.maybe_convert_to_chatml(row) : row
    end

    def tokenize(row)
      return tokenize_completion(row) if row.key?(:prompt)
      return tokenize_chat(row[:messages], DataUtils.chat_options(row)) if row.key?(:messages)

      text = row.fetch(@args.dataset_text_field) do
        raise ConfigurationError, "Expected a #{@args.dataset_text_field}, messages or prompt column"
      end
      { input_ids: DataUtils.token_ids(@tokenizer, DataUtils.ensure_suffix(text, @tokenizer.eos_token)) }
    end

    def tokenize_chat(messages, options)
      return @tokenizer.encode_chat(messages, **options).slice(:input_ids) unless @args.assistant_only_loss

      check_assistant_mask(@tokenizer.encode_chat(messages, chat_template: training_template, **options))
    end

    # Szablon z zaznaczonymi odpowiedziami asystenta, jak w SFTTrainer z TRL.
    def training_template
      @training_template ||= @tokenizer.chat_template&.training_version
    end

    def tokenize_completion(row)
      prompt, completion = row.fetch_values(:prompt, :completion)
      masked = @args.assistant_only_loss && prompt.is_a?(Array)
      options = DataUtils.chat_options(row, chat_template: masked ? training_template : nil)
      completion = DataUtils.ensure_suffix(completion, @tokenizer.eos_token) if completion.is_a?(String)
      length, sequences = DataUtils.tokenize_continuations(@tokenizer, prompt, [completion], **options)
      output = { input_ids: sequences[0], completion_mask: ([0] * length) + ([1] * (sequences[0].length - length)) }
      return output unless masked

      output.merge(check_assistant_mask(@tokenizer.encode_chat(prompt + completion, **options)))
    end

    def check_assistant_mask(encoded)
      return encoded if encoded[:assistant_masks].include?(1)

      raise ConfigurationError, 'assistant_only_loss requires an assistant message in every example'
    end

    # Etykiety równe tokenom, z -100 tam, gdzie któraś z masek ma zero.
    def build_labels(row)
      return row.slice(:input_ids, :labels) if row.key?(:labels)

      masks = [row[:assistant_masks]]
      masks << row[:completion_mask] unless @args.completion_only_loss == false
      masks.compact!
      labels = row[:input_ids].each_with_index.map do |id, index|
        masks.all? { |mask| mask[index] == 1 } ? id : IGNORE_INDEX
      end
      { input_ids: row[:input_ids], labels: labels }
    end

    # Usuwa też przykłady, w których po ucięciu nie zostaje żadna etykieta.
    def truncate(dataset)
      method = @args.truncation_mode == :keep_start ? :first : :last
      dataset = dataset.transform do |row|
        row.transform_values do |values|
          values.public_send(method, @args.max_length)
        end
      end
      dataset.filter_rows { |row| row[:labels].any? { |label| label != IGNORE_INDEX } }
    end
  end
end
