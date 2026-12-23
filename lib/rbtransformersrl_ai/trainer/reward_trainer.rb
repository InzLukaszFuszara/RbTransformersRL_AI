# frozen_string_literal: true

module RbTransformersRLAI
  # Uczenie modelu nagrody z par preferencji.
  #
  #   model = Models::SequenceClassifier.from_causal_lm(language_model)
  #   RewardTrainer.new(model: model, tokenizer: tokenizer, train_dataset: pairs, args: RewardConfig.new).train
  #
  # Model ma metodę forward(input_ids, attention_mask:) zwracającą jedną nagrodę dla sekwencji.
  class RewardTrainer < BaseTrainer
    def initialize(args: RewardConfig.new, **options)
      tokenizer = options.fetch(:tokenizer)
      @preprocessor = RewardPreprocessor.new(tokenizer, args)
      @collator = RewardCollator.new(pad_token_id: tokenizer.pad_token_id, pad_to_multiple_of: args.pad_to_multiple_of)
      super
    end

    private

    def prepare_dataset(dataset)
      @preprocessor.call(dataset)
    end

    def collate(rows)
      @collator.call(rows)
    end

    def compute_loss(inputs, _num_items)
      rewards = score(inputs)
      chosen, rejected = TensorUtils.halves(rewards)
      record(rewards.detach, inputs)
      difference = chosen - rejected
      difference -= inputs[:margin] if inputs[:margin]
      loss = Torch.log_sigmoid(difference).mean.neg
      coefficient = args.center_rewards_coefficient
      coefficient ? loss + ((chosen + rejected).square.mean * coefficient) : loss
    end

    def score(inputs)
      TensorUtils.full_precision(model.forward(inputs[:input_ids], attention_mask: inputs[:attention_mask]))
    end

    def record(rewards, inputs)
      chosen, rejected = TensorUtils.halves(rewards)
      metrics.add(min_reward: rewards.min.item, mean_reward: rewards.mean.item, max_reward: rewards.max.item,
                  accuracy: chosen.gt(rejected).to(dtype: :float32).mean.item,
                  margin: (chosen - rejected).mean.item)
      track_tokens(inputs[:attention_mask].sum.item)
    end
  end
end
