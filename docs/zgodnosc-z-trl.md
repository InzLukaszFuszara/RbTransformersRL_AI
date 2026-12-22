# Zgodność z TRL 1.20.0

Wykaz wszystkich publicznych nazw i opcji TRL z odpowiednikiem w gemie albo powodem braku.
[Test](../test/api_test.rb) porównuje go z nazwami zapisanymi z oryginału przez
[tools/api_reference.py](../tools/api_reference.py), więc żadnej nie brakuje. Kreska oznacza brak odpowiednika.

## Moduł `trl`

| TRL | Ruby | Uwagi |
|---|---|---|
| `SFTTrainer` | `SFTTrainer` | |
| `SFTConfig` | `SFTConfig` | |
| `DPOTrainer` | `DPOTrainer` | |
| `DPOConfig` | `DPOConfig` | |
| `KTOTrainer` | `KTOTrainer` | |
| `KTOConfig` | `KTOConfig` | |
| `RewardTrainer` | `RewardTrainer` | |
| `RewardConfig` | `RewardConfig` | |
| `GRPOTrainer` | `GRPOTrainer` | bez vLLM, narzędzi i środowisk; zastępuje je `rollout_func` |
| `GRPOConfig` | `GRPOConfig` | |
| `RLOOTrainer` | `RLOOTrainer` | |
| `RLOOConfig` | `RLOOConfig` | |
| `DistillationTrainer` | `DistillationTrainer` | jeden nauczyciel, w tym samym procesie |
| `DistillationConfig` | `DistillationConfig` | |
| `AsyncGRPOTrainer` | — | wymaga serwera vLLM |
| `AsyncGRPOConfig` | — | wymaga serwera vLLM |
| `BEMACallback` | `BEMACallback` | |
| `LogCompletionsCallback` | `LogCompletionsCallback` | dostaje `prompts:`, zapisuje JSON Lines |
| `SyncRefModelCallback` | `SyncRefModelCallback` | włącza go `sync_ref_model` |
| `RichProgressCallback` | `PrintCallback` | jeden wiersz tekstu zamiast paska postępu |
| `WeaveCallback` | — | klient usługi w Pythonie |
| `DatasetMixtureConfig` | `Dataset.mixture` | tablica Hashy |
| `get_dataset` | `Dataset.mixture` | |
| `ModelConfig` | `CLI::ModelOptions` | |
| `ScriptArguments` | `CLI::ScriptOptions` | |
| `TrlParser` | `CLI::Arguments` | |
| `scripts` | `CLI` | polecenie `rbtrl` |
| `init_zero_verbose` | — | ustawia dzienniki bibliotek Pythona |
| `get_peft_config` | `LoraConfig` | |
| `get_quantization_config` | — | brak bitsandbytes w LibTorch C++ |
| `create_reference_model` | `Models.create_reference_model` | |
| `models` | `Models` | |
| `trainer` | `BaseTrainer` | |
| `pack_dataset` | `Packing.pack_dataset` | |
| `data_utils` | `DataUtils` | |
| `apply_chat_template` | `DataUtils.apply_chat_template` | |
| `maybe_apply_chat_template` | `DataUtils.maybe_apply_chat_template` | |
| `extract_prompt` | `DataUtils.extract_prompt` | |
| `maybe_extract_prompt` | `DataUtils.maybe_extract_prompt` | |
| `unpair_preference_dataset` | `DataUtils.unpair_preference_dataset` | |
| `maybe_unpair_preference_dataset` | `DataUtils.maybe_unpair_preference_dataset` | |
| `is_conversational` | `DataUtils.conversational?` | |
| `is_conversational_from_value` | `DataUtils.conversational_from_value?` | |
| `maybe_convert_to_chatml` | `DataUtils.maybe_convert_to_chatml` | |
| `chat_template_utils` | `ChatTemplates` | |
| `get_training_chat_template` | `ChatTemplates.training_template` | |
| `clone_chat_template` | — | szablon podaje się w konstruktorze tokenizera |
| `add_response_schema` | — | rozmowa z narzędziami przez `rollout_func` |
| `supports_tool_calling` | — | rozmowa z narzędziami przez `rollout_func` |
| `prepare_multimodal_messages` | — | modele obrazu nie są obsługiwane |

## Moduł `trl.rewards`

| TRL | Ruby | Uwagi |
|---|---|---|
| `accuracy_reward` | `Rewards.accuracy_reward` | bez całek, sum, granic i pochodnych |
| `reasoning_accuracy_reward` | `Rewards.reasoning_accuracy_reward` | jak wyżej |
| `think_format_reward` | `Rewards.think_format_reward` | |
| `get_cosine_scaled_reward` | `Rewards.get_cosine_scaled_reward` | |
| `get_repetition_penalty_reward` | `Rewards.get_repetition_penalty_reward` | |
| `get_soft_overlong_punishment` | `Rewards.get_soft_overlong_punishment` | |

## Moduł `trl.experimental`

| TRL | Ruby | Uwagi |
|---|---|---|
| `gkd` | `GKDTrainer` | |
| `orpo` | `ORPOTrainer` | |
| `cpo` | `CPOTrainer` | |
| `online_dpo` | `OnlineDPOTrainer` | bez vLLM i sędziów; `rollout_func` |
| `kto` | `KTOTrainer` | |
| `distillation` | `DistillationTrainer` | |
| `merge_model_callback` | `MergeModelCallback` | metody liniowa i slerp |
| `bema_for_ref_model` | — | nie zaplanowano; `sync_ref_model` też przesuwa model odniesienia |
| `async_distillation` | — | wymaga serwera vLLM |
| `async_grpo` | — | wymaga serwera vLLM |
| `server_distillation` | — | wymaga serwera z modelem nauczyciela |
| `openreward` | — | klient usługi w Pythonie |
| `gmpo` | — | nie zaplanowano |
| `gold` | — | nie zaplanowano |
| `iw_opd` | — | nie zaplanowano |
| `sdft` | — | nie zaplanowano |
| `sdpo` | — | nie zaplanowano |
| `utils` | — | funkcje wewnętrzne |

## Opcje konfiguracji

Pozostałe opcje dodane przez TRL mają w gemie tę samą nazwę i wartość domyślną. Opcje odziedziczone z `TrainingArguments`
gem ma tylko te, które wymienia `TrainingConfig`.

### Bez odpowiednika

| Opcja | Powód |
|---|---|
| `bf16` | LibTorch C++ nie udostępnia tu autocast; typ wag wybiera `dtype` w `from_pretrained` |
| `cast_lm_head_to_fp32` | logity są zawsze liczone w `float32` |
| `activation_offloading` | rozszerzenie Pythona |
| `ds3_gather_for_generation` | brak DeepSpeed |
| `dataset_num_proc` | przygotowanie danych działa w jednym procesie |
| `dataset_kwargs` | opcje biblioteki datasets |
| `model_init_kwargs`, `trust_remote_code` | trener dostaje gotowy model |
| `teacher_model_name_or_path`, `teacher_model_revision`, `teacher_model_init_kwargs` | trener dostaje model w `teacher_model:` |
| `reward_model_path` | trener dostaje model w `reward_funcs:` |
| `chat_template_path`, `eos_token`, `pad_token`, `padding_value` | ustawia je konstruktor tokenizera |
| `router_aux_loss_coef` | brak modeli z mieszaniną ekspertów |
| `remove_unused_columns` | wszystkie kolumny zbioru trafiają do funkcji nagrody |
| `is_encoder_decoder` | tylko modele przyczynowe |
| `generation_kwargs`, `cache_implementation` | opcje generowania z Transformers |
| `generate_during_eval` | zastępuje ją `LogCompletionsCallback` |
| `log_multimodal`, `log_unique_prompts`, `log_completions_hub_repo` | opcje usług do dzienników |
| `max_tool_calling_iterations` | rozmowa z narzędziami przez `rollout_func` |
| `use_transformers_continuous_batching`, `transformers_continuous_batching_config`, `use_transformers_paged` | generowanie z Transformers |
| `use_vllm`, `vllm_*` | brak vLLM |

### W pojedynczych konfiguracjach

| Konfiguracja | Opcja | Powód |
|---|---|---|
| `DPOConfig` | `padding_free` | niezaimplementowane; wpływa tylko na szybkość |
| `KTOConfig` | `train_sampling_strategy` | kolejność wierszy w epoce jest zawsze stała |
| `GKDConfig` | `max_new_tokens` | nazywa się `max_completion_length` |
| `OnlineDPOConfig` | `max_new_tokens` | nazywa się `max_completion_length` |
| `OnlineDPOConfig` | `max_length` | długie prompty trzeba skrócić samemu |
| `ORPOConfig` | `max_completion_length` | całość skraca `max_length` |
| `CPOConfig` | `max_completion_length` | całość skraca `max_length` |
| `GKDConfig` | `dataset_text_field`, `truncation_mode`, `packing`, `packing_strategy`, `padding_free`, `eval_packing`, `completion_only_loss`, `assistant_only_loss`, `loss_type` | GKD w TRL ich nie używa |

### Inne wartości domyślne

| Konfiguracja | Opcja | TRL | Ruby | Powód |
|---|---|---|---|---|
| każda | `pad_to_multiple_of` | `"auto"` | `nil` | w TRL działa tylko na GPU; wpływa na szybkość |
| `OnlineDPOConfig` | `beta` | `[0.1]` | `0.1` | to samo znaczenie; lista też działa |
| `GKDConfig` | `shuffle_dataset` | `false` | `true` | w TRL kolejność losuje osobno Trainer |
