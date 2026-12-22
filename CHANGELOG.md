# Dziennik zmian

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
