import { useState } from 'react';
import { load, store } from './storage.js';

// Strony wszystkich projektów w tej samej domenie github.io mają wspólny localStorage.
const KEY = 'rbtransformersrl.completed';

export const completed = () => load(KEY, []);

export function useCompleted(id) {
  const [done, setDone] = useState(() => completed().includes(id));
  const toggle = () => {
    const others = completed().filter((item) => item !== id);
    store(KEY, done ? others : [...others, id]);
    setDone(!done);
  };
  return [done, toggle];
}
