/** Saved-for-later and done state. Kept in localStorage, no account, no server. */
const KEYS = { saved: 'atlas:saved', done: 'atlas:done' } as const;
export type Kind = keyof typeof KEYS;

function read(kind: Kind): Set<string> {
  try {
    const v = JSON.parse(localStorage.getItem(KEYS[kind]) ?? '[]');
    return new Set(Array.isArray(v) ? v.filter((x) => typeof x === 'string') : []);
  } catch {
    return new Set();
  }
}

function write(kind: Kind, set: Set<string>) {
  try {
    localStorage.setItem(KEYS[kind], JSON.stringify([...set]));
  } catch {
    /* private mode: state lasts for this page only */
  }
  window.dispatchEvent(new CustomEvent('atlas:progress', { detail: { kind } }));
}

export const getSet = (kind: Kind) => read(kind);

export function setFlag(kind: Kind, id: string, on: boolean) {
  const s = read(kind);
  if (on) s.add(id);
  else s.delete(id);
  write(kind, s);
}

/** Wire every `[data-row]` under `root`: a save button `[data-save]` and a done checkbox `[data-done]`. */
export function bindRows(root: ParentNode = document) {
  const paint = () => {
    const saved = read('saved');
    const done = read('done');
    root.querySelectorAll<HTMLElement>('[data-row]').forEach((row) => {
      const id = row.dataset.id ?? '';
      const isSaved = saved.has(id);
      const isDone = done.has(id);
      row.dataset.saved = String(isSaved);
      row.dataset.done = String(isDone);
      const save = row.querySelector<HTMLButtonElement>('[data-save]');
      if (save) {
        save.setAttribute('aria-pressed', String(isSaved));
        save.setAttribute('aria-label', isSaved ? 'Remove from saved' : 'Save for later');
      }
      const box = row.querySelector<HTMLInputElement>('[data-done]');
      if (box) box.checked = isDone;
    });
  };

  root.querySelectorAll<HTMLElement>('[data-row]').forEach((row) => {
    const id = row.dataset.id ?? '';
    row.querySelector('[data-save]')?.addEventListener('click', () => setFlag('saved', id, !read('saved').has(id)));
    row.querySelector<HTMLInputElement>('[data-done]')?.addEventListener('change', (e) => setFlag('done', id, (e.target as HTMLInputElement).checked));
  });

  paint();
  window.addEventListener('atlas:progress', paint);
  window.addEventListener('storage', paint);
}
