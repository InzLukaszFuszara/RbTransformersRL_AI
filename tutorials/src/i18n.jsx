import { createContext, useContext } from 'react';

const messages = {
  pl: {
    title: 'Tutoriale RbTransformersRL_AI',
    lead: 'Trenuj modele językowe w Ruby: od pierwszego zdania po uczenie przez wzmacnianie i własne trenery.',
    install: 'Instalacja',
    start: 'Zacznij od instalacji',
    list: 'Lista tutoriali',
    basic: 'Podstawowy',
    intermediate: 'Średnio zaawansowany',
    expert: 'Ekspercki',
    basicLead: 'Dane, tokenizer, dostrajanie, pierwsze DPO, KTO i GRPO.',
    intermediateLead: 'LoRA, modele nagrody, destylacja, wiersz poleceń, pliki Hugging Face.',
    expertLead: 'Własna strata i własny model, narzędzia w GRPO, pełny potok RLHF.',
    done: 'ukończone',
    markDone: 'Oznacz jako ukończony',
    markUndone: 'Oznacz jako nieukończony',
    howTo: (file) => (
      <>
        Utwórz pusty plik <code>{file}</code>. Kod każdego kroku dopisz na jego końcu i uruchom całość poleceniem{' '}
        <code>ruby {file}</code>. Pod kodem widzisz, co wypisze ten krok.
      </>
    ),
    requires: 'Potrzebne dodatkowe gemy:',
    copy: 'Kopiuj',
    copied: 'Skopiowano',
    download: 'Pobierz cały plik',
    output: 'Wynik',
    exercise: 'Ćwiczenie',
    solution: 'Pokaż rozwiązanie',
    solutionHint: 'Dopisz rozwiązanie na końcu pliku.',
    previous: 'Poprzedni',
    next: 'Następny',
    step: 'Krok',
    theme: 'Zmień motyw',
    missing: 'Nie ma takiej strony.',
    source: 'Kod źródłowy',
    license: 'Kod przykładów: GPL-3.0-only. Teksty: CC BY-SA 4.0.',
  },
  en: {
    title: 'RbTransformersRL_AI tutorials',
    lead: 'Train language models in Ruby: from your first sentence to reinforcement learning and custom trainers.',
    install: 'Installation',
    start: 'Start with installation',
    list: 'Tutorial list',
    basic: 'Basic',
    intermediate: 'Intermediate',
    expert: 'Expert',
    basicLead: 'Data, the tokenizer, fine-tuning, your first DPO, KTO and GRPO.',
    intermediateLead: 'LoRA, reward models, distillation, the command line, Hugging Face files.',
    expertLead: 'A custom loss and model, tools in GRPO, a full RLHF pipeline.',
    done: 'completed',
    markDone: 'Mark as completed',
    markUndone: 'Mark as not completed',
    howTo: (file) => (
      <>
        Create an empty file named <code>{file}</code>. Add the code of each step at the end of it and run the whole
        file with <code>ruby {file}</code>. Below the code you can see what that step prints.
      </>
    ),
    requires: 'Additional gems needed:',
    copy: 'Copy',
    copied: 'Copied',
    download: 'Download the whole file',
    output: 'Output',
    exercise: 'Exercise',
    solution: 'Show the solution',
    solutionHint: 'Add the solution at the end of the file.',
    previous: 'Previous',
    next: 'Next',
    step: 'Step',
    theme: 'Change theme',
    missing: 'There is no such page.',
    source: 'Source code',
    license: 'Example code: GPL-3.0-only. Texts: CC BY-SA 4.0.',
  },
};

export const LANGUAGES = Object.keys(messages);

const Language = createContext('pl');
export const LanguageProvider = Language.Provider;

export function useLanguage() {
  const lang = useContext(Language);
  return { lang, t: messages[lang] };
}
