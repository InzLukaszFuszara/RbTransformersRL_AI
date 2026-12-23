# language: pl
Funkcja: Tutoriale eksperckie
  Czytelnik kopiuje kod ze strony, uruchamia go zainstalowanym gemem i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                      | wynik   |
      | Straty policzone ręcznie      | 1.0 1.0 |
      | Własna strata w trenerze      | true    |
      | Własny model w trenerach gema | cold    |
      | Model z kalkulatorem          | true 4; |
      | Pełny potok RLHF              | true    |
