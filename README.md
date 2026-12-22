# RbTransformersRL_AI

Gem `rbtransformersrl_ai` przenosi do Ruby trenery z biblioteki [TRL](https://github.com/huggingface/trl):
dostrajanie nadzorowane (SFT), uczenie z preferencji (DPO) i modele nagrody. Obliczenia wykonuje
[RbTorch_AI](https://rubygems.org/gems/rbtorch_ai), czyli LibTorch, bez Pythona.

Wersja 0.3.0 obejmuje `SFTTrainer`, `DPOTrainer` i `RewardTrainer`. GRPO, RLOO, KTO, LoRA i wczytywanie modeli
z Hugging Face są w planie: [ROADMAP.md](ROADMAP.md).

## Instalacja

Potrzebujesz Ruby 3.3 lub nowszego oraz LibTorch 2.15.0 i kompilatora C++20 dla `rbtorch_ai`
([instrukcja](https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/BUILDING_LINUX.md)). Gem nie jest jeszcze
opublikowany na RubyGems, więc wskaż repozytorium w pliku Gemfile:

```ruby
gem 'rbtransformersrl_ai', git: 'https://github.com/InzLukaszFuszara/RbTransformersRL_AI'
```

```sh
export LIBTORCH="$HOME/.local/opt/libtorch/libtorch-2.15.0-cpu"
bundle install
```

Pierwsza instalacja kompiluje `rbtorch_ai` i trwa kilka lub kilkanaście minut.

## Szybki start

```ruby
require 'rbtransformersrl_ai'
include RbTransformersRLAI

tokenizer = Tokenization::ByteTokenizer.new
model = Models::CausalLM.new(Models::TransformerConfig.new(vocab_size: tokenizer.vocab_size))

trainer = SFTTrainer.new(
  model: model, tokenizer: tokenizer,
  train_dataset: [{ text: 'Ala ma kota.' }],
  callbacks: [PrintCallback.new],
  args: SFTConfig.new(max_steps: 60, learning_rate: 1e-2)
)
trainer.train

ids = model.generate(tokenizer.encode('Ala').ids, max_new_tokens: 20, eos_token_id: tokenizer.eos_token_id)
puts tokenizer.decode(ids) # " ma kota."
model.save_pretrained('model')
```

[examples/sft_dpo_reward.rb](examples/sft_dpo_reward.rb) wykonuje kolejno SFT, DPO i trening modelu nagrody.

## Dane

`train_dataset` to tablica Hashy albo `Dataset`, np. `Dataset.from_jsonl('dane.jsonl')`. Klucze mogą być napisami.

| Trener | Kolumny |
|---|---|
| `SFTTrainer` | `text`, `messages`, `conversations`, `prompt` i `completion` albo gotowe `input_ids` |
| `DPOTrainer` | `chosen`, `rejected` i opcjonalnie `prompt` |
| `RewardTrainer` | jak DPO, opcjonalnie `margin` |

Tekst lub lista wiadomości `{ role:, content: }` działa w każdej kolumnie z treścią. Bez kolumny `prompt` trener DPO
wydziela wspólny początek obu odpowiedzi.

## SFT

```ruby
SFTConfig.new(
  max_length: 1024, packing: true,        # łączy krótkie przykłady (:bfd, :bfd_split, :wrapped)
  assistant_only_loss: true,              # strata tylko z odpowiedzi asystenta
  loss_type: :nll,                        # albo :dft
  per_device_train_batch_size: 4, gradient_accumulation_steps: 2
)
```

Dla kolumn `prompt` i `completion` strata obejmuje domyślnie tylko odpowiedź (`completion_only_loss: false` to zmienia).

## DPO

```ruby
pairs = [{ prompt: 'Niebo jest', chosen: ' niebieskie.', rejected: ' zielone.' }]
trainer = DPOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: pairs,
                         args: DPOConfig.new(beta: 0.1, loss_type: :sigmoid, max_steps: 100))
trainer.train
trainer.log_history.last[:'rewards/margins']
```

Straty: `sigmoid`, `hinge`, `ipo`, `exo_pair`, `nca_pair`, `robust`, `bco_pair`, `sppo_hard`, `aot`, `aot_unpaired`,
`apo_zero`, `apo_down`, `discopop`, `sft`, `sigmoid_norm`, `udpo`. Listę strat łączy się wagami `loss_weights`.
Obsługiwane są też f-dywergencje, `ld_alpha` (LD-DPO), `use_weighting` (WPO), `precompute_ref_log_probs`
i `sync_ref_model`. Bez `ref_model` odniesieniem jest kopia modelu z chwili utworzenia trenera.

## Model nagrody

```ruby
rewarder = Models::SequenceClassifier.from_causal_lm(model)
RewardTrainer.new(model: rewarder, tokenizer: tokenizer, train_dataset: pairs, args: RewardConfig.new).train
```

## Trening

Wszystkie trenery mają `evaluate`, `log_history`, `save_checkpoint` i wznawianie. `eval_steps` i `save_steps` włączają
okresową ewaluację i zapis:

```ruby
args = SFTConfig.new(save_steps: 100, output_dir: 'wyniki')
trainer = SFTTrainer.new(model: model, tokenizer: tokenizer, train_dataset: data, args: args)
trainer.train(resume_from_checkpoint: 'wyniki/checkpoint-100')
```

Wczytuj tylko zaufane punkty kontrolne. Stan generatora losowego nie jest zapisywany, więc wznowienie z dropoutem
nie powtórzy treningu dokładnie.

## Własny model i tokenizer

Model to moduł RbTorchAI z metodą `forward(input_ids, attention_mask:, position_ids:)` zwracającą logity
`[partia, długość, słownik]`. DPO bez `ref_model` wymaga jeszcze metody `config` i konstruktora `new(config)`.

Tokenizer dziedziczy po `Tokenization::Base`. Plik `tokenizer.json` wczytasz po dodaniu gemu
[tokenizers](https://github.com/ankane/tokenizers-ruby):

```ruby
Tokenization::HuggingFaceTokenizer.from_file('tokenizer.json', eos_token: '<|im_end|>')
```

## Zgodność z TRL i ograniczenia

[tools/trl_reference.py](tools/trl_reference.py) uruchamia oryginalny TRL 1.20.0 na małych losowych modelach i zapisuje
wyniki. [Testy](test/trl_parity_test.rb) powtarzają te treningi w Ruby i porównują stratę, miary oraz wagi: 5 wariantów
SFT, 22 DPO i 3 modelu nagrody.

* Sprawdzono tylko CPU i Linux x86_64. Opcja `device` istnieje, ale GPU nie testowano.
* Modele o budowie Llama trenuje się od losowych wag. Wag z Hugging Face jeszcze nie można wczytać.
* `generate` przyjmuje jeden prompt i nie ma pamięci podręcznej, więc jest wolne dla długich tekstów.
* Kolejność losowania danych jest inna niż w Pythonie dla tego samego `seed`.

## Rozwój

```sh
bundle exec rake          # RuboCop i testy
bundle exec rake test
python3 tools/trl_reference.py test/fixtures   # nowe wyniki odniesienia, wymaga pip install trl==1.20.0
```

## Licencja

GPL-3.0-only, jak RbTorch_AI. Gem opiera się na kodzie TRL (Apache 2.0), patrz [NOTICE](NOTICE).
