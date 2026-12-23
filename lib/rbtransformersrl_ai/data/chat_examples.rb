# frozen_string_literal: true

module RbTransformersRLAI
  # Zamiana przykładów z rozmowami na tekst. Trenerzy robią to sami, więc przydaje się tylko do podglądu danych.
  module DataUtils
    # Kolumny przykładu, w których TRL dopuszcza rozmowy.
    CHAT_COLUMNS = [%i[messages], %i[prompt], %i[prompt completion], %i[prompt chosen rejected], %i[chosen rejected],
                    %i[prompt completion label]].map(&:sort).freeze

    module_function

    # Zwraca przykład z tekstem zamiast wiadomości; kolumna messages staje się text. options: argumenty szablonu.
    #
    #   DataUtils.apply_chat_template({ messages: [{ role: 'user', content: 'Cześć' }] }, tokenizer)[:text]
    def apply_chat_template(example, tokenizer, **options)
      columns = example.keys & CHAT_COLUMNS.flatten
      raise ArgumentError, "Unsupported columns: #{columns.join(', ')}" unless CHAT_COLUMNS.include?(columns.sort)

      options = chat_options(example, **options)
      return { text: tokenizer.apply_chat_template(example[:messages], **options) } if example.key?(:messages)

      answers = example.slice(:chosen, :rejected, :completion)
      texts = answers.transform_values do |answer|
        tokenizer.apply_chat_template((example[:prompt] || []) + answer, **options)
      end
      { **split_prompt(example[:prompt], texts, tokenizer, options), **example.slice(:label) }
    end

    # Jak apply_chat_template, ale przykład bez rozmowy zwraca bez zmian.
    def maybe_apply_chat_template(example, tokenizer, **options)
      conversational?(example) ? apply_chat_template(example, tokenizer, **options) : example
    end

    # Jak unpair_preference_dataset, ale zbiór bez kolumn chosen i rejected zwraca bez zmian.
    def maybe_unpair_preference_dataset(dataset)
      dataset.column?(:chosen) && dataset.column?(:rejected) ? unpair_preference_dataset(dataset) : dataset
    end

    # Dzieli teksty na wspólny prompt i odpowiedzi.
    def split_prompt(prompt, texts, tokenizer, options)
      return texts unless prompt

      ending = case prompt.last[:role]
               when 'user', 'tool' then { add_generation_prompt: true }
               when 'assistant' then { continue_final_message: true }
               else raise ArgumentError, "Unsupported role of the last message: #{prompt.last[:role]}"
               end
      start = tokenizer.apply_chat_template(prompt, **options, **ending)
      length = texts.values.map { |text| common_prefix_length(start.chars, text.chars) }.min
      start = start[0, length] if length
      { prompt: start, **texts.transform_values { |text| text.delete_prefix(start) } }
    end
    private_class_method :split_prompt
  end
end
