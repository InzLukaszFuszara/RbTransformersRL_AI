# frozen_string_literal: true

module RbTransformersRLAI
  # Odpowiedzi i zapis modelu po treningu.
  module Publishing
    # Teksty odpowiedzi modelu na prompty: teksty albo listy wiadomości. options: argumenty generate_batch.
    def complete(prompts, **options)
      stops = Rollout.stop_ids(model, tokenizer, chat: prompts.first.is_a?(Array))
      in_eval_mode do
        prompts.each_slice(args.per_device_eval_batch_size).flat_map do |slice|
          ids = slice.map { |prompt| DataUtils.token_ids(tokenizer, prompt, **prompt_options(prompt)) }
          model.generate_batch(ids, eos_token_id: stops, **options).map { |answer| tokenizer.decode(answer) }
        end
      end
    end

    # Zapisuje model (z adapterem tylko adapter), tokenizer i kartę modelu README.md. card: argumenty ModelCard.
    def save_model(directory = args.output_dir, **card)
      model.save_pretrained(directory)
      tokenizer.save_pretrained(directory) if tokenizer.respond_to?(:save_pretrained)
      File.write(File.join(directory, 'README.md'),
                 ModelCard.new(self, model_name: File.basename(File.expand_path(directory)), **card).to_s)
      directory
    end

    private

    def prompt_options(prompt)
      prompt.is_a?(Array) ? { add_generation_prompt: true } : {}
    end

    def in_eval_mode
      was_training = training?
      model.eval
      yield
    ensure
      training_mode(was_training)
    end
  end
end
