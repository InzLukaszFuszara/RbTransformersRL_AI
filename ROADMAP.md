# Plan rozwoju

Celem jest odpowiednik publicznego API [TRL](https://github.com/huggingface/trl) w Ruby, na tensorach RbTorch_AI.
Punktem odniesienia jest TRL 1.20.0. Wersje powstają po kolei, a każda musi dać działający gem.

Kryteria odbioru każdej wersji:

* treningi odtworzone w Ruby zgadzają się z oryginalnym TRL (`tools/trl_reference.py`, `test/trl_parity_test.rb`);
* testy jednostkowe i RuboCop bez błędów;
* opis w README, wpis w CHANGELOG i działający przykład.

## Wersje

| Wersja | Zakres | Stan |
|---|---|---|
| 0.1.0 | Dane, tokenizacja, model przyczynowy, pętla treningowa, `SFTTrainer` | gotowa |
| 0.2.0 | `DPOTrainer` | gotowa |
| 0.3.0 | `RewardTrainer` | gotowa |
| 0.4.0 | Modele z Hugging Face | gotowa |
| 0.5.0 | Generowanie partiami i `GRPOTrainer` | gotowa |
| 0.6.0 | `RLOOTrainer` i `KTOTrainer` | gotowa |
| 0.7.0 | LoRA | gotowa |
| 0.8.0 | `DistillationTrainer` i metody eksperymentalne | gotowa |
| 0.9.0 | Wiersz poleceń i narzędzia | gotowa |
| 1.0.0 | Audyt zgodności i stabilne API | gotowa |
| 1.1.0 | Ruby od 3.1 do 4.0 | gotowa |

### 0.1.0 — podstawy i SFT

* [x] `Dataset`, rozpoznawanie formatów, `extract_prompt`, `unpair_preference_dataset`, `pack_dataset`
* [x] Tokenizer bajtowy, adapter gemu tokenizers, szablon ChatML z maską odpowiedzi asystenta
* [x] Model o budowie Llama z maską dla wierszy spakowanych
* [x] AdamW, harmonogramy, akumulacja gradientu, ewaluacja, punkty kontrolne, wywołania zwrotne
* [x] SFT: strata NLL i DFT, `completion_only_loss`, `assistant_only_loss`, `packing`, `padding_free`

### 0.2.0 — DPO

* [x] 16 strat, `loss_weights`, f-dywergencje, `ld_alpha`, `use_weighting`
* [x] `precompute_ref_log_probs`, `sync_ref_model`

### 0.3.0 — model nagrody

* [x] Klasyfikator sekwencji, `margin`, `center_rewards_coefficient`

### 0.4.0 — modele z Hugging Face

* [x] Odczyt i zapis `model.safetensors` (także w częściach) oraz `config.json`
* [x] Llama, Qwen2 i Qwen3: różnice w budowie, skalowanie RoPE, wspólne osadzenia
* [x] Szablony rozmów Jinja z `tokenizer_config.json`, `get_training_chat_template` dla rodzin Llama 3, Qwen2,
  Qwen2.5, Qwen3, SmolLM2 i DeepSeek R1 Distill
* [x] Typy `float16` i `bfloat16`, `gradient_checkpointing`
* Odbiór: logity małych losowych modeli zapisanych przez Transformers są zgodne.
  Próba na prawdziwych wagach: zobacz 1.0.0.

### 0.5.0 — GRPO

* [x] Generowanie partiami z pamięcią podręczną kluczy, `top_k`, `top_p`, `min_p`, kary za powtórzenia
* [x] Funkcje nagrody: `think_format_reward`, `get_soft_overlong_punishment`, `get_repetition_penalty_reward`, własne
  bloki i modele nagrody
* [x] Normalizacja przewag, wiele funkcji nagrody z wagami, `num_iterations`, `rollout_func`
* [x] Straty `grpo`, `bnpo`, `dr_grpo`, `dapo`, `cispo`, `sapo`, `luspo`, `vespo`; kara KL i premia za entropię
* Odbiór: strata dla zapisanych odpowiedzi zgodna z TRL, wzrost nagrody w zadaniu testowym.

### 0.6.0 — RLOO i KTO

* [x] `RLOOTrainer` na wspólnym generowaniu z 0.5.0
* [x] `KTOTrainer`: dane bez par, straty KTO i APO
* [x] `accuracy_reward` z porównywaniem wyrażeń matematycznych, bez całek, sum, granic i pochodnych

### 0.7.0 — LoRA

* [x] Adaptery LoRA dla warstw liniowych: zapis zgodny z PEFT, scalanie, włączanie i wyłączanie
* [x] `peft_config` we wszystkich trenerach; w DPO model bez adaptera jako odniesienie

### 0.8.0 — destylacja i metody eksperymentalne

* [x] `DistillationTrainer` z jednym nauczycielem i `GKDTrainer`
* [x] ORPO, CPO (także SimPO i AlphaPO), Online DPO, `BEMACallback`
* [x] `MergeModelCallback`: metody liniowa i slerp; TIES i DARE z mergekit pominięte

### 0.9.0 — narzędzia

* [x] Polecenie `rbtrl` z podpoleceniami `sft`, `dpo`, `reward`, `grpo`, `kto`, `rloo`, `distillation`, `env`
  i konfiguracją YAML
* [x] Karty modeli, `LogCompletionsCallback`, zapis dziennika do CSV i JSON Lines
* [x] Dane z Polars, Parquet i CSV, łączenie zbiorów i podział na treningowy i testowy

### 1.0.0 — stabilne API

* [x] [Tabela](docs/zgodnosc-z-trl.md) wszystkich nazw publicznych i opcji TRL z odpowiednikiem w Ruby albo powodem braku
* [x] Pomiary szybkości i pamięci (`tools/benchmark.rb`, `tools/benchmark.py`)
* [x] Dokumentacja RDoc (`rake rdoc`) i samouczek po [polsku](docs/samouczek.md) i [angielsku](docs/tutorial.md)
* [x] Testy na ARM64 w CI
* [x] Próba na prawdziwych wagach z Hugging Face (CPU): SmolLM2-135M-Instruct i Qwen2.5-0.5B-Instruct

### 1.1.0 — starsze wersje Ruby

* [x] Ruby 3.1 i 3.2, najstarsze obsługiwane przez `rbtorch_ai`
* [x] Testy w CI na Ruby 3.1, 3.2, 3.3, 3.4 i 4.0
* [x] Instalacja z pakietem Ruby z Ubuntu 24.04

## Dalsze plany

* [ ] Próba na GPU: potrzebna karta NVIDIA

## Poza planem do 1.0

| Obszar TRL | Powód |
|---|---|
| vLLM, `AsyncGRPOTrainer`, OpenEnv | zależą od serwera i bibliotek Pythona; możliwy później klient HTTP |
| DeepSpeed, FSDP, Accelerate, Triton | rozszerzenia Pythona i CUDA; trening działa w jednym procesie |
| Modele obrazu i tekstu | wymagają procesorów obrazu z Transformers |
| Kwantyzacja bitsandbytes | brak odpowiednika w LibTorch C++ |
| Weave, Trackio, Comet | klienty Pythona; zapis dziennika zapewniają własne wywołania zwrotne |
