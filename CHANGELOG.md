# Dziennik zmian

## 1.1.1

Poprawki współpracy z gemami rbmujocogym_ai i rbtorchrl_ai.

* Funkcja nagrody może zwrócić tensor, np. wynik `compute_reward` albo `step` z rbmujocogym_ai, albo tablicę tensorów
  z jedną liczbą. Wcześniej trenery zgłaszały `NoMethodError`. NaN oznacza brak nagrody, tak jak `nil`.
* `deep_copy` w `CausalLM` i `SequenceClassifier`. Dzięki temu funkcje straty z rbtorchrl_ai mogą utworzyć sieć docelową
  z modelu językowego.

## 1.1.0

* Gem działa na Ruby od 3.1 do 4.0. Wcześniej wymagał co najmniej 3.3.
* [35 tutoriali](https://inzlukaszfuszara.github.io/RbTransformersRL_AI/) po polsku i po angielsku. Scenariusze Cucumber
  wykonują każdy z nich.
* Poprawka: `save_model` i wczytywanie plików z polskimi znakami działają też w terminalu bez UTF-8 (`LC_ALL=C`).

## 1.0.0

* Pierwsza stabilna wersja, taka sama w działaniu jak 1.0.0.rc1. GPU jeszcze nie sprawdzono.
* Poprawka testów: szablony Llama 3.2 wstawiają dzisiejszą datę, więc testy przechodziły tylko w dniu zapisania wyników.
* Próba na prawdziwych wagach SmolLM2 i Qwen2.5 oraz testy na ARM64.

## 1.0.0.rc1

* Poprawka: pamięć tensorów jest zwalniana po każdym kroku treningu i w czasie generowania. Wcześniej Ruby sprzątał ją
  za rzadko i zużycie rosło z każdym krokiem.
* Poprawka: domyślne `learning_rate` w `GKDConfig` to 2e-5, jak w TRL.
* `DataUtils.apply_chat_template`, `maybe_apply_chat_template` i `maybe_unpair_preference_dataset`.
* `eval_packing` w `SFTConfig`, `log_completions` i `num_completions_to_print` w trenerach z generowaniem, lista `beta`
  dla kolejnych epok w `OnlineDPOConfig`.
* Wykaz zgodności z TRL, samouczek po polsku i angielsku, `rake rdoc` i pomiary szybkości.

## 0.9.0

* Polecenie `rbtrl`: trening SFT, DPO, KTO, GRPO, RLOO, modelu nagrody i destylacja z wiersza poleceń lub pliku YAML.
* `Dataset.load` dla plików JSON Lines, JSON, CSV i Parquet oraz katalogów ze zbiorem, `Dataset.from_polars`,
  `Dataset.mixture` i `train_test_split`.
* `save_model` zapisuje model, tokenizer i kartę modelu (`ModelCard`), a `complete` zwraca odpowiedzi modelu.
* `JsonlLogCallback`, `CsvLogCallback` i `LogCompletionsCallback`.
* Nowa zależność: `csv`, które od Ruby 3.4 nie jest częścią biblioteki standardowej.

## 0.8.0

* `DistillationTrainer` i `GKDTrainer`: uczeń zbliża rozkład tokenów do nauczyciela na odpowiedziach własnych, nauczyciela
  albo ze zbioru.
* `ORPOTrainer`, `CPOTrainer` (straty `sigmoid`, `hinge`, `ipo`, `simpo`, `alphapo`) i `OnlineDPOTrainer`.
* `BEMACallback`: średnia krocząca wag. `MergeModelCallback` i `Models.merge`: łączenie wag dwóch modeli.
* Wywołania zwrotne mają zdarzenia `on_train_begin` i `on_train_end`.

## 0.7.0

* LoRA: `LoraConfig`, `peft_config` we wszystkich trenerach oraz `add_adapter`, `load_adapter`, `save_adapter`,
  `without_adapter` i `merge_adapter` w modelach. Pliki adapterów są zgodne z PEFT.
* Z adapterem model odniesienia nie wymaga kopii wag, a punkty kontrolne zawierają tylko adapter.
* Zmiana: warstwy liniowe modeli to `Models::Linear` zamiast `RbTorchAI::Nn::LinearImpl`. Nazwy i format wag są te same.

## 0.6.0

* `RLOOTrainer` i `RLOOConfig`: przewaga nad pozostałymi odpowiedziami, kara KL w nagrodzie, `reward_clip_range`
  i `normalize_advantages`. Generowanie i funkcje nagrody są wspólne z `GRPOTrainer`.
* `KTOTrainer` i `KTOConfig`: pojedyncze oceny odpowiedzi, straty `kto` i `apo_zero_unpaired`, wagi ocen,
  `precompute_ref_log_probs` i `sync_ref_model`.
* `Rewards`: `accuracy_reward`, `reasoning_accuracy_reward` i `get_cosine_scaled_reward`. Wyniki w LaTeX porównuje
  `MathAnswer`.

## 0.5.0

* `GRPOTrainer` i `GRPOConfig`: 8 strat, kara KL, premia za entropię, wiele funkcji nagrody z wagami, modele nagrody,
  wielokrotny trening na tych samych odpowiedziach i własne generowanie (`rollout_func`).
* `Rewards`: `think_format_reward`, `get_repetition_penalty_reward` i `get_soft_overlong_punishment`.
* `generate_batch` z pamięcią podręczną kluczy oraz `top_k`, `top_p`, `min_p` i `repetition_penalty`, dostępnymi też
  w `generate`.
* `forward` modelu przyjmuje `logits_to_keep` i `cache`.

## 0.4.0

* `from_pretrained` i `save_pretrained` w formacie Hugging Face: `config.json` i `model.safetensors`, także w częściach.
  Zapisy z wersji 0.3.0 (`model.pt`) nadal się wczytują.
* Modele Qwen2 i Qwen3, `head_dim`, wyrazy wolne, `attention_dropout` oraz skalowanie RoPE `linear`, `llama3` i `yarn`.
* Szablony rozmów Jinja (`ChatTemplates::JinjaTemplate`), `ChatTemplates.training_template`,
  `HuggingFaceTokenizer.from_pretrained` i `save_pretrained`, kolumny `tools` i `chat_template_kwargs`.
* Wagi `float16` i `bfloat16` oraz `gradient_checkpointing`.
* Zmiana: własny szablon rozmowy dla `ByteTokenizer` ma metodę `special_tokens` zamiast stałej `SPECIAL_TOKENS`.

## 0.3.0

* `RewardTrainer`, `RewardConfig` i `Models::SequenceClassifier`: trening modelu nagrody z marginesem i centrowaniem.

## 0.2.0

* `DPOTrainer` i `DPOConfig`: 16 strat i ich łączenie, f-dywergencje, LD-DPO, WPO, wcześniej policzone
  prawdopodobieństwa odniesienia i synchronizacja modelu odniesienia.

## 0.1.0

* `SFTTrainer` i `SFTConfig`: tekst, rozmowy, prompt z odpowiedzią, pakowanie, partie bez uzupełnienia, straty NLL i DFT.
* Pętla treningowa: AdamW, harmonogramy, akumulacja gradientu, ewaluacja, punkty kontrolne i wywołania zwrotne.
* `Dataset`, `DataUtils`, `Packing`, tokenizer bajtowy i adapter gemu tokenizers.
* `Models::CausalLM` o budowie Llama.
* Testy zgodności z TRL 1.20.0.
