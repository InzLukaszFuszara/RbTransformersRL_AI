# frozen_string_literal: true

# Czas kroku i pamięć gema na losowym modelu. Te same pomiary dla TRL: tools/benchmark.py.
# Uruchomienie: OMP_NUM_THREADS=4 bundle exec ruby -Ilib tools/benchmark.rb
require 'rbtransformersrl_ai'

include RbTransformersRLAI # rubocop:disable Style/MixinUsage

STEPS = 12
WARMUP = 2
LENGTH = 128
CONFIG = { vocab_size: 4096, hidden_size: 256, intermediate_size: 768, num_hidden_layers: 4,
           num_attention_heads: 8 }.freeze

# Zapamiętuje czas po każdym kroku.
class Clock < Callback
  def initialize
    super
    @times = []
  end

  def on_step_end(_trainer)
    @times << Process.clock_gettime(Process::CLOCK_MONOTONIC)
  end

  # Mediana czasu kroku w milisekundach.
  def median
    gaps = @times.each_cons(2).map { |before, after| (after - before) * 1000 }.drop(WARMUP - 1).sort
    gaps[gaps.length / 2]
  end
end

def ids(random, count) = Array.new(count) { random.rand(10...4096) }
def model = Models::CausalLM.new(Models::TransformerConfig.new(**CONFIG))

def training(type, config, rows, **options)
  clock = Clock.new
  args = config.new(max_steps: STEPS, per_device_train_batch_size: 4, logging_steps: 100, max_length: LENGTH, **options)
  type.new(model: model, tokenizer: Tokenization::ByteTokenizer.new, train_dataset: rows, args: args,
           callbacks: [clock]).train
  clock.median
end

def generation
  subject = model
  prompts = Array.new(4) { ids(Random.new(0), 32) }
  times = Array.new(4) do
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    subject.generate_batch(prompts, max_new_tokens: 64)
    (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started) * 1000
  end
  times.drop(1).sort[1]
end

random = Random.new(0)
rows = Array.new(48) { { input_ids: ids(random, LENGTH) } }
puts format('SFT, krok: %.0f ms', training(SFTTrainer, SFTConfig, rows))
letters = ->(count) { Array.new(count) { random.rand(97..122).chr }.join }
pairs = Array.new(48) { { prompt: letters.call(64), chosen: letters.call(63), rejected: letters.call(63) } }
puts format('DPO, krok: %.0f ms', training(DPOTrainer, DPOConfig, pairs))
puts format('Generowanie 4 x 64 tokeny: %.0f ms', generation)
puts format('Największa pamięć procesu: %d MB', File.read('/proc/self/status')[/VmHWM:\s+(\d+)/, 1].to_i / 1024)
