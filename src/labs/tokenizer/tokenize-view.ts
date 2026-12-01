// The Tokenize view: live token chips from the real GPT encodings.
import { DEFAULT_ENCODING, ENCODINGS, encodingInfo, getLoadedEncoder, loadEncoder, type EncodingId } from './encodings';
import { analyzeTokens, charsPerToken, countChars, describeToken, explainPartial, toHex, visibleWhitespace, type TokenInfo } from './logic';
import { DEFAULT_TEXT, SAMPLES } from './samples';
import { debounce, h, need } from './dom';

const MAX_CHIPS = 2000;
const DEBOUNCE_MS = 80;
const TINTS = 6;
const HEX_PREVIEW = 8;
const number = new Intl.NumberFormat('en-US');

export function initTokenize(root: HTMLElement): void {
  const textEl = need<HTMLTextAreaElement>(root, '#tk-text');
  const encEl = need<HTMLSelectElement>(root, '#tk-encoding');
  const idsEl = need<HTMLInputElement>(root, '#tk-ids');
  const wsEl = need<HTMLInputElement>(root, '#tk-ws');
  const bytesEl = need<HTMLInputElement>(root, '#tk-bytes');
  const outEl = need<HTMLElement>(root, '#tk-out');
  const chipsEl = need<HTMLOListElement>(root, '#tk-chips');
  const readoutEl = need<HTMLElement>(root, '#tk-readout');
  const statusEl = need<HTMLElement>(root, '#tk-status');
  const overflowEl = need<HTMLElement>(root, '#tk-overflow');
  const encLabelEl = need<HTMLElement>(root, '#tk-enc-label');
  const statTokens = need<HTMLElement>(root, '#st-tokens');
  const statChars = need<HTMLElement>(root, '#st-chars');
  const statCpt = need<HTMLElement>(root, '#st-cpt');
  const cmpEl = need<HTMLElement>(root, '#tk-cmp');
  const loadAllEl = need<HTMLButtonElement>(root, '#tk-load-all');
  const samplesEl = need<HTMLElement>(root, '#tk-samples');

  const state = { encoding: DEFAULT_ENCODING as EncodingId, text: DEFAULT_TEXT };
  const loading = new Set<EncodingId>();
  const failed = new Set<EncodingId>();
  const counts = new Map<EncodingId, { text: string; tokens: number }>();

  let infos: TokenInfo[] = [];
  let chipEls: HTMLElement[] = [];
  let hovered = -1;
  let focused = -1;

  // ---------- loading ----------

  function request(id: EncodingId): void {
    if (getLoadedEncoder(id) || loading.has(id)) return;
    loading.add(id);
    failed.delete(id);
    render();
    loadEncoder(id)
      .catch(() => failed.add(id))
      .finally(() => {
        loading.delete(id);
        render();
      });
  }

  // ---------- render ----------

  function render(): void {
    const enc = getLoadedEncoder(state.encoding);
    encLabelEl.textContent = state.encoding;

    if (!enc) {
      renderCompare();
      infos = [];
      chipEls = [];
      chipsEl.replaceChildren();
      overflowEl.hidden = true;
      outEl.setAttribute('aria-busy', failed.has(state.encoding) ? 'false' : 'true');
      statusEl.hidden = false;
      statusEl.replaceChildren();
      if (failed.has(state.encoding)) {
        const id = state.encoding;
        statusEl.append(
          h('span', {}, `Could not load ${id}. Check your connection, then `),
          Object.assign(h('button', { class: 'btn sm', attrs: { type: 'button' } }, 'try again'), { onclick: () => request(id) }),
        );
      } else {
        statusEl.append(`Loading ${state.encoding}, about ${encodingInfo(state.encoding).approxMB} MB, once per visit…`);
      }
      setStats(null);
      return;
    }

    outEl.setAttribute('aria-busy', 'false');
    statusEl.hidden = true;
    const ids = enc.encode(state.text);
    infos = analyzeTokens(ids, enc.tokenBytes);
    counts.set(enc.id, { text: state.text, tokens: ids.length });
    setStats(ids.length);
    buildChips();
    renderCompare();
    showReadout();
  }

  function setStats(tokenCount: number | null): void {
    if (tokenCount === null) {
      statTokens.textContent = statChars.textContent = statCpt.textContent = '–';
      return;
    }
    const chars = countChars(state.text);
    const cpt = charsPerToken(chars, tokenCount);
    statTokens.textContent = number.format(tokenCount);
    statChars.textContent = number.format(chars);
    statCpt.textContent = cpt === null ? '–' : cpt.toFixed(1);
  }

  function buildChips(): void {
    const showWs = wsEl.checked;
    const frag = document.createDocumentFragment();
    chipEls = [];
    const shown = Math.min(infos.length, MAX_CHIPS);
    for (let i = 0; i < shown; i++) {
      const t = infos[i];
      const text = showWs ? visibleWhitespace(t.text) : t.text.replace(/[\r\n]/g, '');
      const li = h(
        'li',
        { class: t.partial ? 'tk partial' : 'tk', attrs: { 'aria-label': describeToken(t) } },
        h('span', { class: 't' }, text),
        h('span', { class: 'i' }, String(t.id)),
        h('span', { class: 'b' }, toHex(t.bytes, HEX_PREVIEW)),
      );
      li.dataset.i = String(i);
      li.dataset.c = String(i % TINTS);
      li.tabIndex = i === 0 ? 0 : -1;
      chipEls.push(li);
      frag.append(li);
      // Keep the line structure of the input: one break per newline in the token.
      const breaks = Math.min(t.text.split('\n').length - 1, 10);
      for (let b = 0; b < breaks; b++) frag.append(h('li', { class: 'br', attrs: { 'aria-hidden': 'true' } }));
    }
    chipsEl.replaceChildren(frag);
    hovered = focused = -1;
    if (infos.length > shown) {
      overflowEl.hidden = false;
      overflowEl.textContent = `Showing the first ${number.format(shown)} of ${number.format(infos.length)} tokens. The counts cover all of the text.`;
    } else {
      overflowEl.hidden = true;
    }
  }

  // ---------- readout ----------

  function showReadout(): void {
    const i = hovered >= 0 ? hovered : focused;
    const t = i >= 0 ? infos[i] : undefined;
    readoutEl.replaceChildren();
    if (!t) {
      readoutEl.append(h('span', { class: 'muted' }, infos.length ? 'Hover or focus a token to see its id, bytes and text.' : 'Type some text to see its tokens.'));
      return;
    }
    const part = (label: string, value: string) =>
      h('span', { class: 'rd' }, h('span', { class: 'k' }, label), ' ', h('b', {}, value));
    readoutEl.append(
      part('Token', `${t.index + 1} of ${number.format(infos.length)}`),
      part('id', String(t.id)),
      part('bytes', toHex(t.bytes, 24) || 'none'),
      part('text', `“${visibleWhitespace(t.text)}”`),
    );
    if (t.partial) {
      readoutEl.append(h('span', { class: 'tag partial-tag' }, 'partial UTF-8'), h('span', { class: 'rd note' }, explainPartial(t)));
    }
  }

  const indexOf = (target: EventTarget | null): number => {
    const li = (target as HTMLElement | null)?.closest<HTMLElement>('.tk');
    return li?.dataset.i ? Number(li.dataset.i) : -1;
  };

  chipsEl.addEventListener('mouseover', (e) => {
    const i = indexOf(e.target);
    if (i !== hovered) {
      hovered = i;
      showReadout();
    }
  });
  chipsEl.addEventListener('mouseleave', () => {
    hovered = -1;
    showReadout();
  });
  chipsEl.addEventListener('focusin', (e) => {
    const i = indexOf(e.target);
    if (i < 0) return;
    chipEls.forEach((c, k) => (c.tabIndex = k === i ? 0 : -1));
    focused = i;
    showReadout();
  });
  chipsEl.addEventListener('focusout', (e) => {
    if (indexOf(e.relatedTarget) < 0) {
      focused = -1;
      showReadout();
    }
  });
  chipsEl.addEventListener('keydown', (e) => {
    const from = indexOf(e.target);
    if (from < 0) return;
    const last = chipEls.length - 1;
    const next =
      e.key === 'ArrowRight' || e.key === 'ArrowDown' ? Math.min(last, from + 1)
      : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? Math.max(0, from - 1)
      : e.key === 'Home' ? 0
      : e.key === 'End' ? last
      : -1;
    if (next < 0) return;
    e.preventDefault();
    hovered = -1;
    chipEls[next].focus();
  });

  // ---------- compare strip ----------

  function renderCompare(): void {
    const rows: { id: EncodingId; tokens: number | null }[] = ENCODINGS.map(({ id }) => {
      const enc = getLoadedEncoder(id);
      if (!enc) return { id, tokens: null };
      const cached = counts.get(id);
      if (cached && cached.text === state.text) return { id, tokens: cached.tokens };
      const tokens = enc.encode(state.text).length;
      counts.set(id, { text: state.text, tokens });
      return { id, tokens };
    });
    const max = Math.max(1, ...rows.map((r) => r.tokens ?? 0));
    cmpEl.replaceChildren(
      ...rows.map(({ id, tokens }) => {
        const info = encodingInfo(id);
        const row = h('li', { class: id === state.encoding ? 'cmp-row current' : 'cmp-row' });
        const name = h('span', { class: 'cmp-name' }, h('b', {}, id), h('span', {}, info.models));
        let middle: HTMLElement;
        if (tokens === null) {
          const busy = loading.has(id);
          const btn = h('button', { class: 'btn sm', attrs: { type: 'button' } }, busy ? 'Loading…' : failed.has(id) ? 'Retry' : `Load, about ${info.approxMB} MB`);
          btn.disabled = busy;
          btn.addEventListener('click', () => request(id));
          middle = h('span', { class: 'cmp-load' }, btn);
        } else {
          const bar = h('i');
          bar.style.width = `${(tokens / max) * 100}%`;
          middle = h('span', { class: 'cmp-track', attrs: { 'aria-hidden': 'true' } }, bar);
        }
        row.append(name, middle, h('span', { class: 'cmp-n' }, tokens === null ? '–' : number.format(tokens)));
        if (tokens !== null) row.setAttribute('aria-label', `${id}: ${tokens} tokens`);
        return row;
      }),
    );
    const missing = ENCODINGS.filter(({ id }) => !getLoadedEncoder(id));
    loadAllEl.hidden = missing.length === 0;
    loadAllEl.disabled = missing.every(({ id }) => loading.has(id));
  }

  loadAllEl.addEventListener('click', () => ENCODINGS.forEach(({ id }) => request(id)));

  // ---------- inputs ----------

  const onType = debounce(() => {
    state.text = textEl.value;
    render();
  }, DEBOUNCE_MS);
  textEl.addEventListener('input', onType);

  encEl.addEventListener('change', () => {
    state.encoding = encEl.value as EncodingId;
    request(state.encoding);
    render();
  });

  const syncToggles = () => {
    chipsEl.classList.toggle('show-ids', idsEl.checked);
    chipsEl.classList.toggle('show-bytes', bytesEl.checked);
  };
  idsEl.addEventListener('change', syncToggles);
  bytesEl.addEventListener('change', syncToggles);
  wsEl.addEventListener('change', () => {
    buildChips();
    showReadout();
  });

  for (const sample of SAMPLES) {
    const btn = need<HTMLButtonElement>(samplesEl, `[data-sample="${sample.id}"]`);
    btn.addEventListener('click', () => {
      textEl.value = sample.text;
      state.text = sample.text;
      render();
    });
  }

  // ---------- start ----------

  textEl.value = state.text;
  encEl.value = state.encoding;
  syncToggles();
  render();
  request(state.encoding);
}
