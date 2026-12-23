# RbTransformersRL_AI

Gem `rbtransformersrl_ai` przenosi do Ruby trenery z biblioteki [TRL](https://github.com/huggingface/trl):
dostrajanie nadzorowane (SFT), uczenie z preferencji (DPO, KTO), uczenie przez wzmacnianie (GRPO, RLOO),
destylację i modele nagrody. Obliczenia wykonuje [RbTorch_AI](https://rubygems.org/gems/rbtorch_ai), czyli LibTorch,
bez Pythona.

Wersja 1.0.0 obejmuje `SFTTrainer`, `DPOTrainer`, `KTOTrainer`, `GRPOTrainer`, `RLOOTrainer`, `RewardTrainer`,
`DistillationTrainer` i metody eksperymentalne (GKD, ORPO, CPO, Online DPO) oraz modele Llama, Qwen2 i Qwen3 w formacie
Hugging Face, także z adapterami LoRA. Trening można też uruchomić poleceniem `rbtrl`. Działanie sprawdzono na CPU,
a na GPU jeszcze nie.

[35 tutoriali po polsku i angielsku](https://inzlukaszfuszara.github.io/RbTransformersRL_AI/) |
[Samouczek](docs/samouczek.md) ([English](docs/tutorial.md)) | [Zgodność z TRL](docs/zgodnosc-z-trl.md) |
[Plan rozwoju](ROADMAP.md)

## Instalacja

Potrzebujesz Ruby 3.3 lub nowszego oraz LibTorch 2.15.0 i kompilatora C++20 dla `rbtorch_ai`
([instrukcja](https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/BUILDING_LINUX.md)). Pakiet
`ruby-full` z Ubuntu 24.04 to Ruby 3.2, za stary dla tego gema. Zainstaluj nowszy, na przykład przez
[rbenv](https://github.com/rbenv/rbenv) lub [ruby-build](https://github.com/rbenv/ruby-build). Gem nie jest jeszcze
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

## Wiersz poleceń

```sh
bundle exec rbtrl sft --model_name_or_path Qwen3-0.6B --dataset_name dane.jsonl --output_dir wynik --learning_rate 1e-5
bundle exec rbtrl grpo --config grpo.yaml --max_steps 100
```

Polecenia `sft`, `dpo`, `kto`, `grpo`, `rloo`, `reward` i `distillation` przyjmują opcje konfiguracji danego trenera.
Listę pokazuje `rbtrl dpo --help`, a wersje do zgłoszenia błędu `rbtrl env`.

* Plik YAML ma te same nazwy opcji ([przykład](examples/sft.yaml)), a argumenty polecenia mają przed nim pierwszeństwo.
* Listy podaje się po spacji (`--reward_weights 0.3 1.5`). Sama nazwa włącza opcję, a `--no_shuffle_dataset` wyłącza.
* `--use_peft` z opcjami `--lora_r`, `--lora_alpha`, `--lora_target_modules` uczy adapter LoRA.
* Ewaluacja wymaga `--eval_steps` oraz `--test_split_size 0.1` albo katalogu ze zbiorem testowym.
* Funkcje nagrody: `--reward_funcs accuracy_reward` albo własne: `--require nagrody.rb --reward_funcs Nagrody.dlugosc`.
* W `output_dir` powstają model, tokenizer, karta modelu `README.md` i dziennik `log.jsonl` (`--report_to csv` zmienia
  format). Model i dane muszą być na dysku: polecenie niczego nie pobiera.

## Modele z Hugging Face

Pobierz katalog modelu (`config.json`, `*.safetensors`, `tokenizer.json`, `tokenizer_config.json`), dodaj gem
[tokenizers](https://github.com/ankane/tokenizers-ruby) i podaj ścieżkę:

```ruby
tokenizer = Tokenization::HuggingFaceTokenizer.from_pretrained('Qwen3-0.6B')
model = Models::CausalLM.from_pretrained('Qwen3-0.6B', dtype: :float32) # bez dtype typ z pliku, np. :bfloat16
# ... trening ...
model.save_pretrained('wynik')
tokenizer.save_pretrained('wynik') # katalog wczytuje też Transformers
```

* `config.json` musi mieć `model_type` równe `llama`, `qwen2` lub `qwen3`. Działa skalowanie RoPE `linear`, `llama3`
  i `yarn`. Ustawienia, których gem nie zna, zgłaszają błąd zamiast dawać inne wyniki.
* Szablon rozmowy Jinja z plików modelu wykonuje interpreter gema. Przy `assistant_only_loss` znane szablony (Llama 3,
  Qwen2, Qwen2.5, Qwen3, SmolLM2, DeepSeek R1 Distill) zastępuje wersja z TRL, która zaznacza odpowiedzi asystenta.
* Kolumny `tools` i `chat_template_kwargs` zbioru trafiają do szablonu.
* `gradient_checkpointing: true` w konfiguracji trenera zmniejsza zużycie pamięci kosztem czasu.
* Trening w `:bfloat16` lub `:float16` trzyma w tym typie także wagi, bo LibTorch C++ nie udostępnia tu autocast.
  Małe zmiany wag mogą ginąć w zaokrągleniach, więc do treningu lepszy jest `:float32` albo LoRA.

Przykład: [examples/hugging_face_model.rb](examples/hugging_face_model.rb).

## Dane

`train_dataset` to tablica Hashy albo `Dataset`. Klucze mogą być napisami.

```ruby
Dataset.load('dane.jsonl')              # także .json, .csv i .parquet (wymaga gemu polars-df)
Dataset.load('zbior', split: 'test')    # katalog z plikami test.jsonl lub data/test-00000-of-00001.parquet
Dataset.from_polars(ramka)              # Polars::DataFrame lub LazyFrame
Dataset.mixture([{ path: 'a.jsonl', fraction: 0.7 }, { path: 'b.csv', fraction: 0.3 }])
train, test = Dataset.load('dane.jsonl').train_test_split(test_size: 0.1).values_at(:train, :test)
```

| Trener | Kolumny |
|---|---|
| `SFTTrainer` | `text`, `messages`, `conversations`, `prompt` i `completion` albo gotowe `input_ids` |
| `DPOTrainer` | `chosen`, `rejected` i opcjonalnie `prompt` |
| `KTOTrainer` | `prompt`, `completion` i `label` (dobra czy zła odpowiedź) albo pary jak w DPO |
| `GRPOTrainer`, `RLOOTrainer` | `prompt` i dowolne kolumny dla funkcji nagrody |
| `RewardTrainer` | jak DPO, opcjonalnie `margin` |
| `DistillationTrainer` | `prompt` |
| `GKDTrainer` | `prompt` i `completion` albo `messages` z odpowiedzią na końcu |
| `ORPOTrainer`, `CPOTrainer` | jak DPO |
| `OnlineDPOTrainer` | jak GRPO |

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

## KTO

Do KTO wystarczą pojedyncze oceny odpowiedzi, bez par:

```ruby
oceny = [{ prompt: 'Niebo jest', completion: ' niebieskie.', label: true },
         { prompt: 'Trawa jest', completion: ' czerwona.', label: false }]
KTOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: oceny,
               args: KTOConfig.new(per_device_train_batch_size: 2)).train
```

Straty `loss_type`: `kto` (wymaga co najmniej 2 wierszy w partii) i `apo_zero_unpaired`. Gdy dobrych i złych odpowiedzi
jest nierówno, trener podpowiada wagi `desirable_weight` i `undesirable_weight`. Model odniesienia działa jak w DPO.

## GRPO

Model sam pisze odpowiedzi, a funkcja nagrody je ocenia. Uczy się z tego, które odpowiedzi na ten sam prompt wypadły
lepiej od pozostałych.

```ruby
zgodnosc = ->(completions:, wynik:) { completions.zip(wynik).map { |tekst, liczba| tekst.include?(liczba) ? 1 : 0 } }
trainer = GRPOTrainer.new(
  model: model, tokenizer: tokenizer,
  train_dataset: [{ prompt: '2+2=', wynik: '4' }, { prompt: '3+4=', wynik: '7' }],
  reward_funcs: { zgodnosc: zgodnosc, powtorzenia: Rewards.get_repetition_penalty_reward },
  args: GRPOConfig.new(num_generations: 4, per_device_train_batch_size: 8, max_completion_length: 32,
                       reward_weights: [1.0, 0.2])
)
trainer.train
trainer.completions.first # prompt, odpowiedź, nagrody i przewaga z ostatniego generowania
```

* Funkcja nagrody dostaje argumenty nazwane: `prompts`, `completions`, `completion_ids`, kolumny zbioru, `trainer`
  i `log_metric`. Lambda wymienia tylko potrzebne. Zwraca liczbę na odpowiedź albo `nil`, gdy jej nie ocenia. W rozmowach
  odpowiedź ma postać `[{ role: 'assistant', content: '...' }]`.
* Funkcją nagrody może być też `Models::SequenceClassifier`.
* `per_device_train_batch_size` liczy odpowiedzi, nie prompty. Zbiór musi mieć co najmniej
  `generation_batch_size / num_generations` promptów, a niepełna grupa na końcu epoki jest pomijana.
* Straty `loss_type`: `dapo` (domyślna, jak w TRL), `grpo`, `bnpo`, `dr_grpo`, `cispo`, `sapo`, `luspo`, `vespo`.
* `beta` włącza karę za oddalanie się od modelu odniesienia, `num_iterations` powtarza trening na tych samych
  odpowiedziach, a `entropy_coef` i `use_adaptive_entropy` nagradzają różnorodność.
* `rollout_func: ->(prompts, trainer) { { prompt_ids:, completion_ids: } }` zastępuje generowanie, np. rozmową
  z narzędziami. `env_mask` z zerami wyłącza z uczenia tokeny, których model nie napisał.
* Po wznowieniu odpowiedzi są generowane od nowa, a waga z `use_adaptive_entropy` i model zmieniany przez
  `sync_ref_model` zaczynają od wartości początkowych.

Przykład: [examples/grpo.rb](examples/grpo.rb).

## RLOO

`RLOOTrainer` ma te same argumenty, funkcje nagrody i `rollout_func` co `GRPOTrainer`, ale porównuje nagrodę odpowiedzi
ze średnią pozostałych odpowiedzi na ten sam prompt. Kara za oddalanie się od modelu odniesienia (`beta`, domyślnie 0.05)
zmniejsza nagrodę, a `reward_clip_range: [od, do]` i `normalize_advantages: true` ograniczają jej zakres.

Przykład RLOO i KTO: [examples/rloo_kto.rb](examples/rloo_kto.rb).

## Destylacja

Mniejszy uczeń pisze odpowiedzi i zbliża rozkład swoich tokenów do rozkładu większego nauczyciela:

```ruby
trainer = DistillationTrainer.new(
  model: maly, teacher_model: duzy, tokenizer: tokenizer, train_dataset: [{ prompt: 'Niebo jest' }],
  args: DistillationConfig.new(beta: 0.5, max_completion_length: 64)
)
trainer.train
```

* `beta` wybiera miarę: 0 to dywergencja KL nauczyciela od ucznia, 1 (domyślnie) odwrotna, a wartości pośrednie łączą obie.
* Oba modele muszą mieć ten sam słownik. Jest jeden nauczyciel, w tym samym procesie.
* `GKDTrainer` uczy się na odpowiedziach ucznia w części partii (`lmbda`, domyślnie 0.5), a w pozostałych na odpowiedziach
  ze zbioru albo, z `seq_kd: true`, nauczyciela.

## Metody eksperymentalne

W TRL należą do `trl.experimental`, więc ich ustawienia mogą się zmieniać między wersjami.

* `ORPOTrainer` łączy dostrajanie z uczeniem z preferencji, bez modelu odniesienia.
* `CPOTrainer` ma straty `sigmoid`, `hinge`, `ipo`, `simpo` (SimPO) i `alphapo`. `cpo_alpha` to waga zwykłej straty
  dostrajania.
* `OnlineDPOTrainer` pisze po dwie odpowiedzi na prompt i uczy się wybierać tę z wyższą nagrodą. Funkcje nagrody
  i `rollout_func` działają jak w GRPO. `per_device_train_batch_size` liczy tu prompty.
* `BEMACallback` uśrednia wagi w czasie treningu i zapisuje wynik w `output_dir/bema`.
* `MergeModelCallback.new(target: model_bazowy, method: :slerp, weight: 0.3)` zapisuje połączenie obu modeli
  w podkatalogu `merged` punktu kontrolnego. Metody to `linear` i `slerp`, bez pozostałych z mergekit. Oba wywołania
  zwrotne nie działają z adapterem LoRA.

Przykład: [examples/distillation.rb](examples/distillation.rb).

## Nagroda za poprawny wynik

`Rewards.accuracy_reward` porównuje wynik z odpowiedzi z kolumną `solution`:

```ruby
Rewards.accuracy_reward(completions: ['Wynik: \boxed{\frac{1}{2}}', '\boxed{2}'], solution: ['0.5', '$x=3$']) # [1.0, 0.0]
trainer = RLOOTrainer.new(
  model: model, tokenizer: tokenizer, train_dataset: [{ prompt: 'Ile to 1/2 + 1/4? ', solution: '3/4' }],
  reward_funcs: Rewards.method(:accuracy_reward), args: RLOOConfig.new(num_generations: 2, per_device_train_batch_size: 2)
)
```

* Wynik musi stać w `\boxed{}` albo w LaTeX po słowie „answer”. Gdy `solution` nie zawiera wyniku, odpowiedź nie jest
  oceniana.
* Obsługiwane są liczby, ułamki, procenty, pierwiastki, potęgi, logarytmy, funkcje trygonometryczne, wyrażenia
  ze zmiennymi, równania, nierówności, zbiory, przedziały i macierze.
* Całki, sumy, granice i pochodne nie są liczone: zgadzają się tylko przy identycznym zapisie.
* Wyrażenia ze zmiennymi są porównywane liczbowo w kilku punktach, a nie przez przekształcenia symboliczne.
* `reasoning_accuracy_reward` ocenia tylko tekst po `</think>`, a `get_cosine_scaled_reward(max_len:)` uzależnia nagrodę
  od długości odpowiedzi.

## LoRA

Każdy trener przyjmuje `peft_config`. Uczy się wtedy tylko mały adapter, a wagi modelu się nie zmieniają:

```ruby
trainer = DPOTrainer.new(model: model, tokenizer: tokenizer, train_dataset: pairs, args: DPOConfig.new,
                         peft_config: LoraConfig.new(r: 16, lora_alpha: 32, target_modules: 'all-linear'))
trainer.train
model.save_adapter('adapter')                       # adapter_config.json i adapter_model.safetensors, jak w PEFT
model.without_adapter { model.generate(prompt_ids) } # odpowiedź modelu sprzed treningu
model.merge_adapter                                 # wpisuje adapter do wag; potem zwykłe save_pretrained
```

`model.load_adapter('adapter')` dołącza zapisany adapter, także z PEFT. Z `trainable: true` można go dalej uczyć: wtedy
podaj trenerowi model bez `peft_config`.

* Modelem odniesienia w DPO, KTO, GRPO i RLOO jest ten sam model bez nowego adaptera albo z kopią adaptera, który miał
  wcześniej. Nie zajmuje więc dodatkowej pamięci na wagi. `sync_ref_model` nie działa z adapterem.
* `target_modules` to nazwy warstw (domyślnie `q_proj` i `v_proj`), wyrażenie regularne albo `'all-linear'`. Są też
  `exclude_modules`, `layers_to_transform`, `lora_dropout`, `use_rslora` i `modules_to_save` (tylko warstwy liniowe).
* Do modelu nagrody podaj `task_type: 'SEQ_CLS'`, żeby uczyła się też jego głowica.
* Przy wagach `:bfloat16` lub `:float16` adapter uczy się w `:float32`.
* Dopóki model ma adapter, `save_pretrained` i punkty kontrolne zapisują tylko adapter. Wznowienie wymaga tego samego
  modelu bazowego.
* DoRA, kwantyzacja (QLoRA), wzorce rang i adaptery osadzeń nie są obsługiwane; plik z nimi zgłasza błąd.

Przykład: [examples/lora.rb](examples/lora.rb).

## Generowanie

```ruby
prompts = ['Ala', 'Kot'].map { |text| tokenizer.encode(text).ids }
model.generate_batch(prompts, max_new_tokens: 20, eos_token_id: tokenizer.eos_token_id,
                              temperature: 0.8, top_p: 0.95, generator: RbTorchAI::Generator.new(1))
```

Bez `temperature` model zawsze wybiera najbardziej prawdopodobny token. Są też `top_k`, `min_p` i `repetition_penalty`.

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

`trainer.save_model('model')` zapisuje model, tokenizer i kartę modelu `README.md`, a `trainer.complete(['Ala ma'],
max_new_tokens: 20)` zwraca odpowiedzi modelu. Postęp zapisują wywołania zwrotne:

```ruby
callbacks = [PrintCallback.new, JsonlLogCallback.new, CsvLogCallback.new,                   # miary
             LogCompletionsCallback.new(prompts: ['Ala ma'], freq: 100, max_new_tokens: 20)] # odpowiedzi modelu
```

Wczytuj tylko zaufane punkty kontrolne. Stan generatora losowego nie jest zapisywany, więc wznowienie z dropoutem
nie powtórzy treningu dokładnie.

## Własny model i tokenizer

Model to moduł RbTorchAI z metodą `forward(input_ids, attention_mask:, position_ids:)` zwracającą logity
`[partia, długość, słownik]`. GRPO, RLOO, `DistillationTrainer` i Online DPO wymagają też argumentu `logits_to_keep:`,
a do generowania modułu
`Models::Generation` z argumentem `cache:`. DPO, KTO, RLOO i Online DPO bez `ref_model` wymagają jeszcze metody
`config` i konstruktora `new(config)`, a LoRA modułu `Models::Adapters` i warstw utworzonych przez `Models.linear`.

Tokenizer dziedziczy po `Tokenization::Base`. Sam plik `tokenizer.json` wczytasz tak:

```ruby
Tokenization::HuggingFaceTokenizer.from_file(
  'tokenizer.json', eos_token: '<|im_end|>',
  chat_template: ChatTemplates::JinjaTemplate.new(File.read('chat_template.jinja'))
)
```

## Zgodność z TRL i ograniczenia

[tools/trl_reference.py](tools/trl_reference.py) uruchamia oryginalny TRL 1.20.0 na małych losowych modelach i zapisuje
wyniki. [Testy](test/trl_parity_test.rb) powtarzają te treningi w Ruby i porównują stratę, miary oraz wagi: 5 wariantów
SFT, 22 DPO, 10 KTO, 25 GRPO, 12 RLOO i 3 modelu nagrody. GRPO i RLOO w obu bibliotekach trenują na tych samych,
podanych z góry odpowiedziach. [tools/hugging_face_reference.py](tools/hugging_face_reference.py) zapisuje małe
losowe modele i teksty rozmów z Transformers 5.27.1, a testy porównują z nimi logity i szablony.
[tools/math_reference.py](tools/math_reference.py) zapisuje oceny z math-verify, na którym opiera się `accuracy_reward`
w TRL. Znane różnice ocen wymienia [test](test/math_answer_test.rb).
[tools/lora_reference.py](tools/lora_reference.py) zapisuje 14 treningów LoRA z TRL i PEFT 0.22.0, a
[test](test/lora_parity_test.rb) porównuje miary, adaptery i logity.
[tools/experimental_reference.py](tools/experimental_reference.py) zapisuje 6 treningów `DistillationTrainer`, 4 GKD
z odpowiedziami ze zbioru, 2 ORPO, 7 CPO, 4 Online DPO i 3 z `BEMACallback`
([test](test/experimental_parity_test.rb)). `MergeModelCallback` nie był porównywany z mergekit.

Na 4 rdzeniach CPU krok SFT i DPO małego modelu trwa podobnie długo jak w TRL (różnice do 15% w obie strony), a zużycie
pamięci jest podobne. Generowanie jest 1,2 do 2 razy wolniejsze, bo narzut Ruby na każdą operację liczy się najbardziej
przy małych tensorach. Pomiary: [tools/benchmark.rb](tools/benchmark.rb) i [tools/benchmark.py](tools/benchmark.py).

* Sprawdzono tylko CPU i Linux (x86_64, a testy także na ARM64). Opcja `device` istnieje, ale GPU nie testowano.
* Prawdziwe wagi sprawdzono na CPU dla SmolLM2-135M-Instruct (Llama) i Qwen2.5-0.5B-Instruct (Qwen2). Teksty szablonów,
  tokeny i odpowiedzi bez losowania są takie same jak w Transformers 5.27.1, a logity różnią się najwyżej o 0,00011.
  Na tych modelach działają też krótkie treningi SFT, DPO, GRPO i LoRA. Qwen3 i pozostałych trenerów na prawdziwych
  wagach nie sprawdzono.
* Losowe odpowiedzi w GRPO i RLOO są inne niż w Pythonie dla tego samego `seed`. Zgodne są filtry próbkowania i generowanie
  bez losowania. Opcje vLLM i środowiska OpenEnv nie są obsługiwane.
* Kolejność losowania danych jest inna niż w Pythonie dla tego samego `seed`.

## Rozwój

```sh
bundle exec rake          # RuboCop i testy
bundle exec rake test
bundle exec rake rdoc     # dokumentacja HTML w katalogu doc
python3 tools/trl_reference.py test/fixtures   # nowe wyniki odniesienia, wymaga pip install trl==1.20.0
python3 tools/experimental_reference.py test/fixtures
python3 tools/api_reference.py test/fixtures
python3 tools/hugging_face_reference.py test/fixtures/hugging_face
python3 tools/lora_reference.py test/fixtures/lora   # wymaga też pip install peft==0.22.0
python3 tools/math_reference.py test/fixtures/math_answers.json   # wymaga też pip install math-verify==0.9.0
```

Strona z tutorialami i jej testy: [tutorials/README.md](tutorials/README.md).

## Licencja

Kod: GPL-3.0-only, jak RbTorch_AI. Teksty tutoriali: [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt). Gem opiera się na kodzie TRL (Apache 2.0), patrz [NOTICE](NOTICE).
