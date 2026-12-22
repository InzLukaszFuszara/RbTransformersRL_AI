# Dziennik zmian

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
