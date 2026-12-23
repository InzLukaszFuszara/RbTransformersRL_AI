# frozen_string_literal: true

module RbTransformersRLAI
  # Tokenizacja przykładów wspólna dla preprocesorów trenerów.
  module DataUtils
    module_function

    # Dodaje token końca sekwencji, jeśli go brakuje.
    def ensure_suffix(text, suffix)
      text.end_with?(suffix) ? text : text + suffix
    end

    # Identyfikatory tokenów tekstu albo listy wiadomości.
    def token_ids(tokenizer, input, **options)
      input.is_a?(String) ? tokenizer.encode(input).ids : tokenizer.encode_chat(input, **options)[:input_ids]
    end

    # Argumenty szablonu rozmowy: options i kolumny tools oraz chat_template_kwargs.
    def chat_options(row, **options)
      { **options, **(row[:chat_template_kwargs] || {}), tools: row[:tools] }.compact
    end

    # Tokenizuje prompt i prompt z każdą z odpowiedzi. Zwraca długość promptu wspólną dla wszystkich i listę
    # pełnych sekwencji. Odpowiedź zaczyna się tam, gdzie tokeny przestają się zgadzać.
    # chat_options: argumenty szablonu rozmowy.
    def tokenize_continuations(tokenizer, prompt, continuations, **chat_options)
      options = prompt.is_a?(String) ? {} : { add_generation_prompt: true }
      prompt_ids = token_ids(tokenizer, prompt, **chat_options, **options)
      sequences = continuations.map { |continuation| token_ids(tokenizer, prompt + continuation, **chat_options) }
      length = sequences.map { |ids| common_prefix_length(prompt_ids, ids) }.min
      warn_about_boundary(tokenizer, prompt_ids.drop(length)) if length < prompt_ids.length
      [length, sequences]
    end

    # Ostrzega raz na proces, że prompt tokenizowany osobno różni się od promptu z odpowiedzią.
    def warn_about_boundary(tokenizer, tail)
      return if @boundary_warned

      @boundary_warned = true
      warn 'The tokenized prompt is not a prefix of the tokenized prompt+completion. The completion starts where ' \
           "they diverge and this end of the prompt is left out: #{tokenizer.decode(tail).inspect}"
    end
    private_class_method :warn_about_boundary
  end
end
