# Samouczek

*[English version](tutorial.md)*

Uczymy mały model od zera, od danych po zapis i wiersz poleceń. Wszystko działa na procesorze w minutę. Z prawdziwym
modelem zmienia się tylko jego wczytanie (punkt 7). Kod poniżej wykonuje się po kolei jako jeden program.

## 1. Tokenizer i model

`ByteTokenizer` nie wymaga pliku słownika, bo każdy bajt tekstu jest osobnym tokenem.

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

## 2. Dane

Zbiór to tablica Hashy. Kolumny decydują o sposobie uczenia: `text` oznacza zwykły tekst, a `prompt` i `completion`
pytanie z odpowiedzią. Pliki wczytuje `Dataset.load`.

```ruby
rows = [
  { prompt: 'Stolica Polski:', completion: ' Warszawa' },
  { prompt: 'Stolica Francji:', completion: ' Paryż' }
]
File.write('dane.jsonl', rows.map { |row| "#{JSON.generate(row)}\n" }.join)
dataset = Dataset.load('dane.jsonl')
```

## 3. Dostrajanie nadzorowane (SFT)

Strata obejmuje tylko odpowiedzi, bo zbiór ma kolumnę `completion`.

```ruby
sft = SFTTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: dataset,
  callbacks: [PrintCallback.new],
  args: SFTConfig.new(max_steps: 80, learning_rate: 1e-2, logging_steps: 40)
)
sft.train
puts sft.complete(['Stolica Francji:'], max_new_tokens: 12)
```

`loss` powinna maleć. Jeśli rośnie albo pojawia się NaN, zmniejsz `learning_rate`.

## 4. Uczenie z preferencji (DPO)

Każdy wiersz zawiera odpowiedź lepszą (`chosen`) i gorszą (`rejected`).

```ruby
pairs = [{ prompt: 'Stolica Polski:', chosen: ' Warszawa.', rejected: ' Warszawa' }]
dpo = DPOTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: pairs,
  args: DPOConfig.new(max_steps: 20, learning_rate: 1e-3, logging_steps: 10)
)
dpo.train
puts dpo.log_history.last[:'rewards/margins'] # dodatnie: model woli lepszą odpowiedź
```

## 5. Nagroda zamiast wzorca (GRPO)

Gdy łatwiej ocenić odpowiedź, niż ją napisać, podaj funkcję nagrody. Model pisze po kilka odpowiedzi na każdy prompt
i uczy się tych, które wypadły lepiej.

```ruby
letters = ->(completions:) { completions.map { |text| text.count('a') } }
writer = Models::CausalLM.new(model.config)
grpo = GRPOTrainer.new(
  model: writer, tokenizer: tokenizer, train_dataset: [{ prompt: 'Napisz: ' }] * 4,
  reward_funcs: { letters: letters },
  args: GRPOConfig.new(max_steps: 60, learning_rate: 1e-2, per_device_train_batch_size: 16, num_generations: 8,
                       max_completion_length: 8, logging_steps: 20)
)
grpo.train
grpo.log_history.each { |entry| puts "nagroda: #{entry[:reward].round(2)}" }
```

Zawsze obejrzyj `grpo.completions`. Model potrafi zdobywać nagrodę w sposób, o który nie chodziło.

## 6. LoRA i zapis

Z `peft_config` uczy się tylko mały adapter, a wagi modelu się nie zmieniają.

```ruby
lora = SFTTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: [{ prompt: 'Stolica Włoch:', completion: ' Rzym' }],
  peft_config: LoraConfig.new(r: 8, target_modules: 'all-linear'),
  args: SFTConfig.new(max_steps: 60, learning_rate: 1e-2)
)
lora.train
model.merge_adapter
lora.save_model('wynik')
puts Dir.children('wynik').sort.join(', ')
```

`save_model` zapisuje też kartę modelu `README.md`. Bez `merge_adapter` w katalogu byłby sam adapter.

## 7. Prawdziwy model i wiersz poleceń

Model z Hugging Face (Llama, Qwen2 lub Qwen3) pobierz do katalogu i wczytaj:

```text
tokenizer = Tokenization::HuggingFaceTokenizer.from_pretrained('Qwen3-0.6B')
model = Models::CausalLM.from_pretrained('Qwen3-0.6B', dtype: :float32)
```

Ten sam trening bez pisania programu:

```sh
bundle exec rbtrl sft --model_name_or_path Qwen3-0.6B --dataset_name dane.jsonl --output_dir wynik --use_peft
```

## Co wybrać

| Masz | Użyj |
|---|---|
| teksty lub rozmowy wzorcowe | `SFTTrainer` |
| pary odpowiedzi lepsza i gorsza | `DPOTrainer` |
| pojedyncze oceny dobra lub zła | `KTOTrainer` |
| program, który ocenia odpowiedź | `GRPOTrainer` lub `RLOOTrainer` |
| większy model z tym samym słownikiem | `DistillationTrainer` |
