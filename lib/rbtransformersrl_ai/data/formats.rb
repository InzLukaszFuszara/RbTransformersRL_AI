# frozen_string_literal: true

module RbTransformersRLAI
  # Rozpoznawanie i zamiana formatów danych (trl/data_utils.py). Metody przyjmują Hash z kluczami Symbol
  # i zwracają nowy Hash.
  module DataUtils
    CONVERSATION_KEYS = %i[prompt chosen rejected completion messages].freeze
    CHATML_KEYS = %i[prompt completion chosen rejected messages conversations].freeze
    private_constant :CONVERSATION_KEYS, :CHATML_KEYS

    module_function

    # Czy przykład zawiera wiadomości { role:, content: } zamiast tekstu?
    #
    #   DataUtils.conversational?({ prompt: [{ role: 'user', content: 'Cześć' }] }) # => true
    def conversational?(example)
      key = CONVERSATION_KEYS.find { |name| example.key?(name) }
      message = example[key].first if key && example[key].is_a?(Array)
      message.is_a?(Hash) && message.key?(:role)
    end

    # Czy przykład ma pole conversations z wiadomościami { from:, value: }?
    def conversational_from_value?(example)
      messages = example[:conversations]
      message = messages.first if messages.is_a?(Array)
      message.is_a?(Hash) && message.key?(:from) && message.key?(:value)
    end

    # Zamienia from/value na role/content i conversations na messages.
    def maybe_convert_to_chatml(example)
      example.to_h do |key, value|
        value = value.map { |message| chatml_message(message) } if CHATML_KEYS.include?(key) && value.is_a?(Array)
        [key == :conversations ? :messages : key, value]
      end
    end

    # Wydziela wspólny początek odpowiedzi chosen i rejected jako prompt.
    def extract_prompt(example)
      chosen, rejected = example.values_at(:chosen, :rejected).map { |item| item.is_a?(String) ? item.chars : item }
      split = shared_prefix(chosen, rejected)
      parts = { prompt: chosen[0...split], chosen: chosen[split..], rejected: rejected[split..] }
      example[:chosen].is_a?(String) ? parts.transform_values(&:join) : parts
    end

    # Jak extract_prompt, ale zachowuje istniejący prompt w tym samym formacie co odpowiedzi.
    def maybe_extract_prompt(example)
      return example unless example.key?(:chosen) && example.key?(:rejected)
      return example if example.key?(:prompt) &&
                        conversational?(example.slice(:prompt)) == conversational?(example.slice(:chosen))

      extract_prompt(example)
    end

    # Zamienia pary preferencji na wiersze prompt, completion, label: najpierw wybrane, potem odrzucone.
    def unpair_preference_dataset(dataset)
      rows = [[:chosen, true], [:rejected, false]].flat_map do |key, label|
        dataset.map { |row| row.except(:chosen, :rejected).merge(completion: row[key], label: label) }
      end
      Dataset.new(rows)
    end

    # Liczba początkowych elementów wspólnych dla obu list.
    def common_prefix_length(ids, other_ids)
      limit = [ids.length, other_ids.length].min
      (0...limit).find { |index| ids[index] != other_ids[index] } || limit
    end

    def chatml_message(message)
      return message unless message.is_a?(Hash)

      message.transform_keys({ from: :role, value: :content })
    end
    private_class_method :chatml_message

    # Jak w TRL co najmniej jeden element zostaje w odpowiedzi, a spacja przed nią należy do odpowiedzi.
    def shared_prefix(chosen, rejected)
      raise ArgumentError, 'chosen and rejected must not be empty' if chosen.empty? || rejected.empty?

      split = common_prefix_length(chosen, rejected)
      return split - 1 if split == [chosen.length, rejected.length].min

      split.positive? && chosen[split - 1] == ' ' ? split - 1 : split
    end
    private_class_method :shared_prefix
  end
end
