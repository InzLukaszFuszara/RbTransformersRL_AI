# Tutorial

*[Wersja polska](samouczek.md)*

We train a small model from scratch, from data to saving and the command line. Everything runs on a CPU within a minute.
With a real model only the way you load it changes (step 7). The code below runs in order as a single program.

## 1. Tokenizer and model

`ByteTokenizer` needs no vocabulary file, because every byte of the text is a separate token.

```ruby
require 'rbtransformersrl_ai'
include RbTransformersRLAI

RbTorchAI.manual_seed(0)
tokenizer = Tokenization::ByteTokenizer.new
model = Models::CausalLM.new(
  Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size, hidden_size: 48, num_hidden_layers: 1,
                                num_attention_heads: 2)
)
```

## 2. Data

A dataset is an array of Hashes. Its columns decide how the model learns: `text` means plain text, `prompt` and
`completion` a question with an answer. `Dataset.load` reads files.

```ruby
rows = [
  { prompt: 'Capital of Poland:', completion: ' Warsaw' },
  { prompt: 'Capital of France:', completion: ' Paris' }
]
File.write('data.jsonl', rows.map { |row| "#{JSON.generate(row)}\n" }.join)
dataset = Dataset.load('data.jsonl')
```

## 3. Supervised fine-tuning (SFT)

Only the answers count in the loss, because the dataset has a `completion` column.

```ruby
sft = SFTTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: dataset,
  callbacks: [PrintCallback.new],
  args: SFTConfig.new(max_steps: 80, learning_rate: 1e-2, logging_steps: 40)
)
sft.train
puts sft.complete(['Capital of France:'], max_new_tokens: 12)
```

`loss` should fall. If it grows or becomes NaN, lower `learning_rate`.

## 4. Learning from preferences (DPO)

Every row holds a better answer (`chosen`) and a worse one (`rejected`).

```ruby
pairs = [{ prompt: 'Capital of Poland:', chosen: ' Warsaw.', rejected: ' Warsaw' }]
dpo = DPOTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: pairs,
  args: DPOConfig.new(max_steps: 20, learning_rate: 1e-3, logging_steps: 10)
)
dpo.train
puts dpo.log_history.last[:'rewards/margins'] # positive: the model prefers the better answer
```

## 5. A reward instead of examples (GRPO)

When an answer is easier to grade than to write, pass a reward function. The model writes several answers to every prompt
and learns from the ones that did better.

```ruby
letters = ->(completions:) { completions.map { |text| text.count('a') } }
writer = Models::CausalLM.new(model.config)
grpo = GRPOTrainer.new(
  model: writer, tokenizer: tokenizer, train_dataset: [{ prompt: 'Write: ' }] * 4,
  reward_funcs: { letters: letters },
  args: GRPOConfig.new(max_steps: 60, learning_rate: 1e-2, per_device_train_batch_size: 16, num_generations: 8,
                       max_completion_length: 8, logging_steps: 20)
)
grpo.train
grpo.log_history.each { |entry| puts "reward: #{entry[:reward].round(2)}" }
```

Always look at `grpo.completions`. A model can earn the reward in a way you did not intend.

## 6. LoRA and saving

With `peft_config` only a small adapter learns and the weights of the model stay the same.

```ruby
lora = SFTTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: [{ prompt: 'Capital of Italy:', completion: ' Rome' }],
  peft_config: LoraConfig.new(r: 8, target_modules: 'all-linear'),
  args: SFTConfig.new(max_steps: 60, learning_rate: 1e-2)
)
lora.train
model.merge_adapter
lora.save_model('result')
puts Dir.children('result').sort.join(', ')
```

`save_model` also writes a model card, `README.md`. Without `merge_adapter` the directory would hold only the adapter.

## 7. A real model and the command line

Download a model from Hugging Face (Llama, Qwen2 or Qwen3) to a directory and load it:

```text
tokenizer = Tokenization::HuggingFaceTokenizer.from_pretrained('Qwen3-0.6B')
model = Models::CausalLM.from_pretrained('Qwen3-0.6B', dtype: :float32)
```

The same training without writing a program:

```sh
bundle exec rbtrl sft --model_name_or_path Qwen3-0.6B --dataset_name data.jsonl --output_dir result --use_peft
```

## What to choose

| You have | Use |
|---|---|
| example texts or conversations | `SFTTrainer` |
| pairs of a better and a worse answer | `DPOTrainer` |
| single good or bad ratings | `KTOTrainer` |
| a program that grades an answer | `GRPOTrainer` or `RLOOTrainer` |
| a larger model with the same vocabulary | `DistillationTrainer` |
