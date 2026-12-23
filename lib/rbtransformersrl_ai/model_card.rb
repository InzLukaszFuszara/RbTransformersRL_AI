# frozen_string_literal: true

require 'yaml'

module RbTransformersRLAI
  # Karta modelu w formacie Hugging Face: nagłówek YAML, sposób użycia, metoda, wersje i cytowania.
  #
  #   ModelCard.new(trainer, model_name: 'moj-model', dataset_name: 'moje-dane').to_s
  class ModelCard
    # Nazwa, etykieta, klucz cytowania, numer arXiv i tytuł pracy.
    Method = Struct.new(:name, :tag, :key, :paper_id, :paper_title)

    DISTILLATION = ['agarwal2024on-policy', '2306.13649',
                    'On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes'].freeze
    METHODS = {
      'SFTTrainer' => %w[SFT sft],
      'RewardTrainer' => %w[Reward reward-trainer],
      'DPOTrainer' => ['DPO', 'dpo', 'rafailov2023direct', '2305.18290',
                       'Direct Preference Optimization: Your Language Model is Secretly a Reward Model'],
      'KTOTrainer' => ['KTO', 'kto', 'ethayarajh2024kto', '2402.01306',
                       'KTO: Model Alignment as Prospect Theoretic Optimization'],
      'GRPOTrainer' => ['GRPO', 'grpo', 'shao2024deepseekmath', '2402.03300',
                        'DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models'],
      'RLOOTrainer' => ['RLOO', 'rloo', 'ahmadian2024back', '2402.14740',
                        'Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback ' \
                        'in LLMs'],
      'DistillationTrainer' => ['Distillation', 'distillation', *DISTILLATION],
      'GKDTrainer' => ['GKD', 'gkd', *DISTILLATION],
      'ORPOTrainer' => ['ORPO', 'orpo', 'hong2024orpo', '2403.07691',
                        'ORPO: Monolithic Preference Optimization without Reference Model'],
      'CPOTrainer' => ['CPO', 'cpo', 'xu2024contrastive', '2401.08417',
                       'Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine ' \
                       'Translation'],
      'OnlineDPOTrainer' => ['Online DPO', 'online-dpo', 'guo2024direct', '2402.04792',
                             'Direct Language Model Alignment from Online AI Feedback']
    }.transform_values { |values| Method.new(*values).freeze }.freeze
    DIRECTORY = File.join(__dir__, 'model_card')
    private_constant :Method, :DISTILLATION, :DIRECTORY

    # base_model i dataset_name: nazwy z Hugging Face, na które karta tworzy odnośniki.
    def initialize(trainer, model_name:, base_model: nil, dataset_name: nil, tags: [])
      @names = { 'model_name' => model_name, 'base_model' => base_model, 'dataset_name' => dataset_name }
      @tags = Array(tags)
      @adapter = trainer.model.respond_to?(:adapters?) && trainer.model.adapters?
      @reward = trainer.is_a?(RewardTrainer)
      @method = method_of(trainer.class)
    end

    # Treść pliku README.md.
    def to_s
      template = File.read(File.join(DIRECTORY, 'model_card.jinja'), encoding: 'UTF-8')
      Jinja::Template.new(template).render(
        **@names.compact, 'card_data' => card_data, 'adapter' => @adapter, 'reward' => @reward,
                          'method' => @method.to_h.compact.transform_keys(&:to_s), 'versions' => versions,
                          'citation' => citation(@method.key), 'trl_citation' => citation('vonwerra2020trl')
      ).text
    end

    private

    # Metoda klasy trenera albo najbliższej klasy nadrzędnej z METHODS.
    def method_of(type)
      names = type.ancestors.map { |ancestor| ancestor.name.to_s.split('::').last }
      METHODS[names.find { |name| METHODS.key?(name) }] || Method.new(names.first || 'custom trainer')
    end

    def card_data
      data = { 'base_model' => @names['base_model'], 'datasets' => @names['dataset_name'],
               'library_name' => @adapter ? 'peft' : 'transformers', 'model_name' => @names['model_name'],
               'tags' => ['generated_from_trainer', 'trl', *@method.tag, *@tags].uniq }
      YAML.dump(data.compact).delete_prefix("---\n").strip
    end

    def versions
      { 'RbTransformersRL_AI' => VERSION, 'RbTorch_AI' => Gem.loaded_specs['rbtorch_ai']&.version.to_s,
        'Ruby' => RUBY_VERSION }
    end

    def citation(key)
      return unless key

      @citations ||= File.read(File.join(DIRECTORY, 'citations.bib'), encoding: 'UTF-8').split(/\n\n(?=@)/)
      @citations.find { |entry| entry.start_with?(/@\w+\{#{Regexp.escape(key)},/) }.strip
    end
  end
end
