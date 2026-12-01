import { bindRows, getSet } from './progress';

/** Library filters. Static HTML holds every row. This script only hides and shows them. */
export function initLibrary() {
  const root = document.querySelector<HTMLElement>('[data-library]');
  if (!root) return;
  const rows = [...root.querySelectorAll<HTMLElement>('[data-row]')];
  const groups = [...root.querySelectorAll<HTMLElement>('[data-group]')];
  const q = root.querySelector<HTMLInputElement>('[data-q]')!;
  const srcSel = root.querySelector<HTMLSelectElement>('[data-source-select]')!;
  const onlySaved = root.querySelector<HTMLInputElement>('[data-only-saved]')!;
  const onlyTodo = root.querySelector<HTMLInputElement>('[data-only-todo]')!;
  const shownEl = root.querySelector<HTMLElement>('[data-shown]')!;
  const emptyEl = root.querySelector<HTMLElement>('[data-empty]')!;
  const chips = [...root.querySelectorAll<HTMLButtonElement>('[data-chip]')];

  const sel = (kind: string) => new Set(chips.filter((c) => c.dataset.chip === kind && c.getAttribute('aria-pressed') === 'true').map((c) => c.dataset.value!));

  function apply() {
    const terms = q.value.toLowerCase().split(/\s+/).filter(Boolean);
    const topics = sel('topic');
    const formats = sel('format');
    const levels = sel('level');
    const saved = getSet('saved');
    const done = getSet('done');
    let shown = 0;
    for (const row of rows) {
      const d = row.dataset;
      const ok =
        (!terms.length || terms.every((t) => (d.text ?? '').includes(t))) &&
        (!topics.size || (d.topics ?? '').split(' ').some((t) => topics.has(t))) &&
        (!formats.size || formats.has(d.format ?? '')) &&
        (!levels.size || levels.has(d.level ?? '')) &&
        (!srcSel.value || d.source === srcSel.value) &&
        (!onlySaved.checked || saved.has(d.id ?? '')) &&
        (!onlyTodo.checked || !done.has(d.id ?? ''));
      row.hidden = !ok;
      if (ok) shown++;
    }
    for (const g of groups) g.hidden = !g.querySelector('[data-row]:not([hidden])');
    shownEl.textContent = String(shown);
    emptyEl.hidden = shown > 0;
    writeUrl();
  }

  function writeUrl() {
    const p = new URLSearchParams();
    if (q.value.trim()) p.set('q', q.value.trim());
    for (const k of ['topic', 'format', 'level']) {
      const v = [...sel(k)];
      if (v.length) p.set(k, v.join(','));
    }
    if (srcSel.value) p.set('source', srcSel.value);
    if (onlySaved.checked) p.set('saved', '1');
    if (onlyTodo.checked) p.set('todo', '1');
    const s = p.toString();
    history.replaceState(null, '', s ? `?${s}` : location.pathname);
  }

  function readUrl() {
    const p = new URLSearchParams(location.search);
    q.value = p.get('q') ?? '';
    for (const k of ['topic', 'format', 'level']) {
      const want = new Set((p.get(k) ?? '').split(',').filter(Boolean));
      chips.filter((c) => c.dataset.chip === k).forEach((c) => c.setAttribute('aria-pressed', String(want.has(c.dataset.value!))));
    }
    srcSel.value = p.get('source') ?? '';
    onlySaved.checked = p.get('saved') === '1';
    onlyTodo.checked = p.get('todo') === '1';
  }

  chips.forEach((c) => c.addEventListener('click', () => { c.setAttribute('aria-pressed', String(c.getAttribute('aria-pressed') !== 'true')); apply(); }));
  let t: number | undefined;
  q.addEventListener('input', () => { window.clearTimeout(t); t = window.setTimeout(apply, 80); });
  srcSel.addEventListener('change', apply);
  onlySaved.addEventListener('change', apply);
  onlyTodo.addEventListener('change', apply);
  root.querySelectorAll('[data-clear]').forEach((b) =>
    b.addEventListener('click', () => {
      q.value = '';
      srcSel.value = '';
      onlySaved.checked = false;
      onlyTodo.checked = false;
      chips.forEach((c) => c.setAttribute('aria-pressed', 'false'));
      apply();
      q.focus();
    }),
  );
  window.addEventListener('atlas:progress', () => { if (onlySaved.checked || onlyTodo.checked) apply(); });

  if (matchMedia('(max-width: 900px)').matches) root.querySelector('.filters-box')?.removeAttribute('open');
  bindRows(root);
  readUrl();
  apply();
}
