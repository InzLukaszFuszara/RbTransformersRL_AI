# frozen_string_literal: true

module RbTransformersRLAI
  # Tokenizuje oceny odpowiedzi dla KTO do kolumn prompt_ids, completion_ids i label, a dla oszacowania KL dodaje
  # kl_completion_ids: odpowiedź na poprzedni prompt z tej samej partii.
  class KTOPreprocessor
    def initialize(tokenizer, args)
      @tokenizer = tokenizer
      @args = args
    end

    # Usuwa wiersze, w których sam prompt wypełnia max_length. shuffle: czy pomieszać wiersze?
    def call(dataset, shuffle:)
      rows = tokenized(dataset)
      rows = rows.filter_rows { |row| row[:prompt_ids].length < @args.max_length } if @args.max_length
      rows = rows.to_a
      rows = rows.shuffle(random: Random.new(@args.seed)) if shuffle
      Dataset.new(@args.kl? ? with_other_completions(rows) : rows)
    end

    private

    def tokenized(dataset)
      return dataset if dataset.column?(:prompt_ids) && dataset.column?(:completion_ids)

      dataset = dataset.transform { |row| DataUtils.maybe_extract_prompt(row) } unless dataset.column?(:prompt)
      dataset = DataUtils.unpair_preference_dataset(dataset) if dataset.column?(:chosen)
      raise ConfigurationError, 'KTOTrainer requires a label column' unless dataset.column?(:label)

      dataset.transform { |row| tokenize(row) }
    end

    def tokenize(row)
      prompt, completion = row.fetch_values(:prompt, :completion)
      completion = DataUtils.ensure_suffix(completion, @tokenizer.eos_token) if prompt.is_a?(String)
      length, (ids,) = DataUtils.tokenize_continuations(@tokenizer, prompt, [completion], **DataUtils.chat_options(row))
      { prompt_ids: ids.first(length), completion_ids: ids.drop(length), label: row[:label] ? true : false }
    end

    # Odpowiedzi przesunięte o jeden wiersz w każdej partii treningowej.
    def with_other_completions(rows)
      rows.each_slice(@args.per_device_train_batch_size).flat_map do |batch|
        batch.each_with_index.map { |row, index| row.merge(kl_completion_ids: batch[index - 1][:completion_ids]) }
      end
    end
  end
end
