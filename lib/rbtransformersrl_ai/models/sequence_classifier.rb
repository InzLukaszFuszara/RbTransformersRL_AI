# frozen_string_literal: true

module RbTransformersRLAI
  module Models
    # Model nagrody: jedna liczba dla ostatniego tokenu każdej sekwencji.
    class SequenceClassifier < PretrainedModel
      HEAD = 'score.weight'
      ARCHITECTURE = 'ForSequenceClassification'

      # Kopiuje wspólną część modelu przyczynowego i losuje nową głowicę.
      def self.from_causal_lm(model)
        classifier = Models.build_like(model, self)
        Models.copy_parameters(model, classifier, partial: true)
        classifier
      end

      def initialize(config)
        super(config, 'sequence_classifier')
        @score = register_module('score', Models.linear(config.hidden_size, 1))
        initialize_weights
      end

      # Zwraca nagrody [partia].
      def forward(input_ids, attention_mask: nil)
        scores = @score.forward(@backbone.forward(input_ids, attention_mask: attention_mask)).squeeze(-1)
        return scores.select(1, -1) unless attention_mask

        positions = Torch.arange(input_ids.size(1), device: input_ids.device)
        last = (attention_mask.ne(0).to(dtype: :int64) * positions).argmax(1, true)
        scores.gather(1, last).squeeze(1)
      end
    end
  end
end
