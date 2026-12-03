import { url } from './url';
import './palette.css';

interface Item { k: 'lab' | 'path' | 'topic' | 'source' | 'resource'; t: string; s: string; u: string; x: string; e: 0 | 1 }

const KIND_LABEL: Record<Item['k'], string> = { lab: 'Lab', path: 'Path', topic: 'Topic', source: 'Source', resource: 'Lesson' };
let items: Item[] | null = null;
let loading: Promise<Item[]> | null = null;

/** One download, shared by every caller. A failed download can be retried on the next keystroke. */
function load(): Promise<Item[]> {
  if (items) return Promise.resolve(items);
  loading ??= fetch(url('/search-index.json'))
    .then((res) => {
      if (!res.ok) throw new Error(`search index: HTTP ${res.status}`);
      return res.json() as Promise<Item[]>;
    })
    .then((json) => (items = json))
    .catch((e) => {
      loading = null;
      throw e;
    });
  return loading;
}

function score(it: Item, terms: string[]): number {
  const t = it.t.toLowerCase();
  const s = it.s.toLowerCase();
  const x = it.x.toLowerCase();
  let total = 0;
  for (const q of terms) {
    let sc = 0;
    if (t.startsWith(q)) sc += 6;
    else if (t.split(/\W+/).some((w) => w.startsWith(q))) sc += 5;
    else if (t.includes(q)) sc += 3;
    if (x.includes(q)) sc += 1;
    if (s.includes(q)) sc += 1;
    if (!sc) return 0;
    total += sc;
  }
  return total + (it.k === 'lab' ? 1.5 : it.k === 'topic' ? 1.2 : it.k === 'path' ? 1 : it.k === 'source' ? 0.8 : 0);
}

export function initPalette() {
  document.querySelectorAll<HTMLElement>('[data-palette-open]').forEach((b) => (b.hidden = false));

  const dlg = document.createElement('dialog');
  dlg.className = 'palette';
  dlg.setAttribute('aria-label', 'Search the atlas');
  dlg.innerHTML = `
    <div class="pal-box">
      <input class="pal-input" type="search" placeholder="Search lessons, labs, paths, topics and sources" autocomplete="off" spellcheck="false" aria-label="Search" role="combobox" aria-expanded="true" aria-controls="pal-list" />
      <ul class="pal-list" id="pal-list" role="listbox" aria-label="Results"></ul>
      <p class="pal-foot"><span><kbd>↑</kbd> <kbd>↓</kbd> move</span><span><kbd>Enter</kbd> open</span><span><kbd>Esc</kbd> close</span></p>
    </div>`;
  document.body.append(dlg);
  const input = dlg.querySelector<HTMLInputElement>('.pal-input')!;
  const list = dlg.querySelector<HTMLUListElement>('.pal-list')!;
  let shown: Item[] = [];
  let active = 0;
  let seq = 0; // newest search wins: a slow, older one must not overwrite it

  function paint() {
    list.replaceChildren(
      ...shown.map((it, i) => {
        const li = document.createElement('li');
        li.setAttribute('role', 'option');
        li.id = `pal-${i}`;
        li.setAttribute('aria-selected', String(i === active));
        li.dataset.i = String(i);
        const k = document.createElement('span');
        k.className = `k k-${it.k}`;
        k.textContent = KIND_LABEL[it.k];
        const body = document.createElement('span');
        body.className = 'b';
        const t = document.createElement('span');
        t.className = 't';
        t.textContent = it.t + (it.e ? ' ↗' : '');
        const x = document.createElement('span');
        x.className = 'x';
        x.textContent = it.x;
        body.append(t, x);
        li.append(k, body);
        return li;
      }),
    );
    if (!shown.length) {
      const li = document.createElement('li');
      li.className = 'none';
      li.textContent = 'No match. Try a shorter word.';
      list.append(li);
    }
    input.setAttribute('aria-activedescendant', shown.length ? `pal-${active}` : '');
    list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
  }

  /** Show one message row in place of the results. */
  function note(text: string) {
    shown = [];
    const li = document.createElement('li');
    li.className = 'none';
    li.textContent = text;
    list.replaceChildren(li);
    input.setAttribute('aria-activedescendant', '');
  }

  async function search() {
    const mine = ++seq;
    if (!items) note('Loading search…');
    let all: Item[];
    try {
      all = await load();
    } catch {
      if (mine === seq) note('Search could not load. Check your connection and try again.');
      return;
    }
    if (mine !== seq) return;
    const terms = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) {
      shown = [...all.filter((i) => i.k === 'lab').slice(0, 5), ...all.filter((i) => i.k === 'path').slice(0, 3)];
    } else {
      shown = all
        .map((it) => ({ it, sc: score(it, terms) }))
        .filter((r) => r.sc > 0)
        .sort((a, b) => b.sc - a.sc)
        .slice(0, 12)
        .map((r) => r.it);
    }
    active = 0;
    paint();
  }

  function go(it: Item | undefined) {
    if (!it) return;
    dlg.close();
    if (it.e) window.open(it.u, '_blank', 'noopener');
    else location.href = it.u;
  }

  function open() {
    if (dlg.open) return;
    dlg.showModal();
    input.value = '';
    input.focus();
    search();
  }

  input.addEventListener('input', search);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); active = Math.min(shown.length - 1, active + 1); paint(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); active = Math.max(0, active - 1); paint(); }
    else if (e.key === 'Enter') { e.preventDefault(); go(shown[active]); }
  });
  list.addEventListener('click', (e) => {
    const li = (e.target as HTMLElement).closest<HTMLElement>('[data-i]');
    if (li) go(shown[Number(li.dataset.i)]);
  });
  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
  document.querySelectorAll('[data-palette-open]').forEach((b) => b.addEventListener('click', open));
  document.addEventListener('keydown', (e) => {
    const el = e.target as HTMLElement;
    const typing = el.matches('input, textarea, select, [contenteditable="true"]');
    if ((e.key === '/' && !typing && !e.metaKey && !e.ctrlKey) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
      e.preventDefault();
      open();
    }
  });
}
