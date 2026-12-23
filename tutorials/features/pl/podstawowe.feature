# language: pl
Funkcja: Tutoriale podstawowe
  Czytelnik kopiuje kod ze strony, uruchamia go zainstalowanym gemem i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                           | wynik                          |
      | Pierwszy trening                   | sat on the mat. ran home.      |
      | Tekst jako tokeny                  | źródło                         |
      | Co jest w modelu                   | 16448                          |
      | Pisanie tekstu token po tokenie    | 11                             |
      | Losowe odpowiedzi                  | true                           |
      | Zbiór danych                       | 7                              |
      | Dane z plików                      | [:prompt, :completion, :label] |
      | Sprawdzanie na nowych danych       | true                           |
      | Pytania i odpowiedzi               | false                          |
      | Rozmowy i szablon                  | [:messages] Hello!             |
      | Model, który rozmawia              | 74                             |
      | Ustawienia treningu                | 40                             |
      | Dziennik treningu                  | 60                             |
      | Współczynnik uczenia               | 0.01                           |
      | Zapis i wczytanie modelu           | 4                              |
      | Wznawianie treningu                | 40                             |
      | Pierwsze uczenie z preferencji     | true                           |
      | Kciuk w górę lub w dół             | hot. true cold. false          |
      | Funkcje nagrody                    | [1.0, 0.0, 0.0]                |
      | Pierwsze uczenie przez wzmacnianie | true                           |
