# frozen_string_literal: true

module RbTransformersRLAI
  # Zamienia odpowiedzi na tensory i dzieli je na partie treningowe.
  class RolloutBatches
    # Tensory z jedną kolumną na token odpowiedzi.
    COMPLETION_TENSORS = %i[completion_ids completion_mask loss_mask old_logps sampling_logps ref_logps].freeze
    private_constant :COMPLETION_TENSORS

    def initialize(args, pad_token_id)
      @args = args
      @pad_token_id = pad_token_id
    end

    # rollout: Rollout::Result, skipped: czy pominąć odpowiedź w stracie, osobno dla każdej odpowiedzi.
    # num_items to liczba tokenów, na których model się uczy.
    def tensors(rollout, skipped)
      masks = rollout.completion_ids.zip(skipped).map { |ids, skip| [skip ? 0 : 1] * ids.length }
      learned = learned_tokens(masks, rollout.env_mask)
      {
        **prompts(rollout.prompt_ids),
        **sampling(rollout.logprobs),
        completion_ids: pad(rollout.completion_ids, @pad_token_id),
        completion_mask: pad(masks, 0),
        loss_mask: pad(learned, 0),
        num_items: learned.sum(&:sum)
      }
    end

    # Partie kolejnych kroków. position: numer partii od początku treningu.
    def split(tensors, position)
      items = tensors.delete(:num_items)
      lengths = TensorUtils.to_flat_ids(tensors[:completion_mask].sum([1]))
      order(lengths, position).each_slice(@args.per_device_train_batch_size).map do |rows|
        picked = Torch.tensor(rows, device: @args.device)
        trim(tensors.transform_values { |tensor| tensor.index_select(0, picked) }).merge(num_items: items)
      end
    end

    private

    def learned_tokens(masks, env_mask)
      return masks unless env_mask

      masks.zip(env_mask).map { |mask, own| mask.zip(own).map { |one, two| one * two } }
    end

    def prompts(rows)
      { prompt_ids: pad(rows, @pad_token_id, padding_side: :left),
        prompt_mask: pad(rows.map { |ids| [1] * ids.length }, 0, padding_side: :left) }
    end

    def sampling(logprobs)
      logprobs ? { sampling_logps: pad(logprobs, 0.0, dtype: :float32) } : {}
    end

    def pad(rows, value, **options)
      TensorUtils.pad(rows, padding_value: value, pad_to_multiple_of: @args.pad_to_multiple_of, **options)
                 .to(device: @args.device)
    end

    # Losowa kolejność, w której partie jednego kroku optymalizatora mają odpowiedzi podobnej długości, aby
    # ograniczyć uzupełnianie.
    def order(lengths, position)
      shuffled = lengths.each_index.to_a.shuffle(random: Random.new(@args.seed + position))
      shuffled.each_with_index.sort_by { |row, place| [optimizer_steps(position, place), lengths[row], place] }
              .map(&:first)
    end

    # Suma numerów kroków optymalizatora, w których trenowana jest odpowiedź na miejscu place. Równa suma oznacza
    # te same kroki.
    def optimizer_steps(position, place)
      first = position + (place / @args.per_device_train_batch_size)
      @args.num_iterations.times.sum do |iteration|
        (first + (iteration * @args.steps_per_generation)) / @args.gradient_accumulation_steps
      end
    end

    # Usuwa końcowe kolumny, które w całej partii są uzupełnieniem.
    def trim(tensors)
      longest = [tensors[:completion_mask].sum([1]).max.item, 1].max
      multiple = @args.pad_to_multiple_of
      longest = longest.fdiv(multiple).ceil * multiple if multiple
      tensors.to_h { |name, tensor| [name, COMPLETION_TENSORS.include?(name) ? tensor.narrow(1, 0, longest) : tensor] }
    end
  end
end
