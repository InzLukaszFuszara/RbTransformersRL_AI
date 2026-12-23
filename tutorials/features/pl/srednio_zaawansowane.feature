# language: pl
Funkcja: Tutoriale średnio zaawansowane
  Czytelnik kopiuje kod ze strony, uruchamia go zainstalowanym gemem i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                           | wynik                                                                                                 |
      | LoRA: ucz mały dodatek             | 2048                                                                                                  |
      | Długie i krótkie przykłady         | 5 5                                                                                                   |
      | DPO bez niespodzianek              | true                                                                                                  |
      | Model nagrody                      | true                                                                                                  |
      | Kilka nagród naraz                 | normalize_then_sum                                                                                    |
      | RLOO i trzymanie się wzorca        | [0.33, -1.0, -1.0, 1.67]                                                                              |
      | Destylacja                         | honey. milk.                                                                                          |
      | Preferencje bez modelu odniesienia | false                                                                                                 |
      | Trening z wiersza poleceń          | books                                                                                                 |
      | Modele w formacie Hugging Face     | lm_head.weight [20, 32] model.embed_tokens.weight [20, 32] model.layers.0.input_layernorm.weight [32] |
