# frozen_string_literal: true

require_relative 'test_helper'
require_relative 'parity_support'

# Porównuje destylację i metody eksperymentalne z wynikami oryginalnego TRL zapisanymi przez
# tools/experimental_reference.py.
class ExperimentalParityTest < Minitest::Test
  include ParitySupport

  EXPECTED = JSON.parse(File.read(File.join(FIXTURES, 'experimental_reference.json')), symbolize_names: true)
  LENGTH_REWARD = ->(completion_ids:) { completion_ids.map { |ids| ids.length / 2.0 } }
  DIGITS_REWARD = ->(completion_ids:) { completion_ids.map { |ids| (ids.sum % 7) / 3.0 } }

  EXPECTED[:distillation][:cases].each do |name, expected|
    define_method(:"test_distillation_#{name}") do
      args = DistillationConfig.new(per_device_train_batch_size: 6, max_completion_length: 7, shuffle_dataset: false,
                                    **options(expected))
      check(expected, DistillationTrainer.new(**common(policy, EXPECTED[:distillation][:rows]),
                                              teacher_model: reference, args: args,
                                              rollout_func: rollout(REFERENCE[:grpo][:completions])))
    end
  end

  EXPECTED[:gkd].each do |name, expected|
    define_method(:"test_gkd_#{name}") do
      rows = REFERENCE[:completions]
      args = GKDConfig.new(lmbda: 0.0, shuffle_dataset: false, **options(expected))
      check(expected, GKDTrainer.new(**common(policy, rows), teacher_model: reference, args: args))
    end
  end

  { orpo: [ORPOTrainer, ORPOConfig], cpo: [CPOTrainer, CPOConfig] }.each do |kind, (trainer, config)|
    EXPECTED[kind].each do |name, expected|
      define_method(:"test_#{kind}_#{name}") do
        # Oryginał liczy średnie logity także z uzupełnienia i promptu.
        logs = expected[:logs].map { |log| log.except(:'logits/chosen', :'logits/rejected') }
        check({ **expected, logs: logs },
              trainer.new(**common(policy, REFERENCE[:pairs]), args: config.new(**options(expected))))
      end
    end
  end

  EXPECTED[:online_dpo][:cases].each do |name, expected|
    define_method(:"test_online_dpo_#{name}") do
      rows, completions = EXPECTED[:online_dpo].values_at(:rows, :completions)
      # Gem ustawia obok siebie obie odpowiedzi na ten sam prompt.
      completions = completions.map { |ids| ids.each_slice(rows.length).to_a.transpose.flatten(1) }
      args = OnlineDPOConfig.new(per_device_train_batch_size: 3, max_completion_length: 5, shuffle_dataset: false,
                                 **options(expected))
      check(expected, OnlineDPOTrainer.new(**common(policy, rows), ref_model: reference, args: args,
                                                                   reward_funcs: [LENGTH_REWARD, DIGITS_REWARD],
                                                                   rollout_func: rollout(completions)))
    end
  end

  EXPECTED[:bema].each do |name, expected|
    define_method(:"test_bema_#{name}") do
      Dir.mktmpdir do |directory|
        callback = BEMACallback.new(**expected[:options])
        args = SFTConfig.new(output_dir: directory, max_steps: 5, learning_rate: 1e-2, warmup_steps: 1)
        rows = REFERENCE[:pairs].map { |row| { text: row[:prompt] + row[:chosen] } }
        SFTTrainer.new(**common(policy, rows), args: args, callbacks: [callback]).train
        saved = Models::CausalLM.from_pretrained(File.join(directory, 'bema'))
        [callback.running_model, saved].each do |model|
          assert_values expected[:weight], Models.named(model)['model.layers.0.self_attn.q_proj.weight'], 2e-4
        end
      end
    end
  end

  private

  def rollout(batches)
    generated = batches.each
    lambda do |prompts, trainer|
      { prompt_ids: prompts.map { |prompt| trainer.tokenizer.encode(prompt).ids }, completion_ids: generated.next }
    end
  end
end
