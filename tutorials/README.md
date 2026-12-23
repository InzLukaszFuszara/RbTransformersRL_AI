# Tutoriale RbTransformersRL_AI

35 tutoriali po polsku i po angielsku: 20 podstawowych, 10 średnio zaawansowanych i 5 eksperckich.
Czytaj je na [stronie projektu](https://inzlukaszfuszara.github.io/RbTransformersRL_AI/) albo otwórz w przeglądarce plik docs/index.html (bez serwera i Node.js).
GitHub Pages publikuje katalog docs z gałęzi main po każdym scaleniu.

35 tutorials in Polish and English: 20 basic, 10 intermediate and 5 expert ones.
Read them on the [project site](https://inzlukaszfuszara.github.io/RbTransformersRL_AI/) or open docs/index.html in a browser (no server or Node.js needed).

## Zmiana treści

Każdy tutorial to jeden plik `content/NN-nazwa.yml` z tekstem w obu językach, wspólnym kodem i jego wynikiem (`output`).
Strona (React i Bootstrap) jest w `src`. Potrzebujesz Node.js 22 lub nowszego i zainstalowanego gema.

```sh
npm ci
npm run dev                     # podgląd na żywo
npm run outputs                 # porównaj wyniki programów z polami output
npm run outputs -- --write 03   # zapisz wyniki tutorialu 03, potem przejrzyj je w git diff
npm run build                   # odtwórz docs/index.html; zapisz ten plik w repozytorium
```

Nie wypisuj w kodzie wartości zależnych od procesora, liczby wątków lub wersji Ruby: surowych strat, losowanych
odpowiedzi ani całych obiektów Hash. Zamiast nich wypisz wartość zaokrągloną albo wynik porównania.

## Testy

Scenariusze Gherkin w `features` otwierają docs/index.html w Chromium i robią to, co czytelnik: wybierają tutorial z listy,
klikają „Kopiuj”, dopisują kod do pliku, uruchamiają go po każdym kroku i porównują wynik ze stroną, a na końcu wykonują
rozwiązanie ćwiczenia. Każdy tutorial przechodzi w obu językach.

```sh
npx playwright install chromium # raz
npm run test:install            # instaluje gem według strony Instalacja w tutorials/.home, trwa kilkanaście minut
npm test                        # buduje stronę i uruchamia pozostałe scenariusze
npm test -- --name 'Pierwszy trening'
```

`npm test` używa gema z `tutorials/.home`, a gdy tego katalogu nie ma, gema zainstalowanego w systemie.
Po zmianie kodu gema zainstaluj go ponownie, bo scenariusze nie czytają katalogu `lib`.
