// The Train BPE view: learn merges one step at a time, then encode new text with them.
import { BYTE_VOCAB, buildVocab, bytesPerToken, countPairs, encodeBpe, tokenLabel, trainBpe, type BpeModel } from './bpe';
import { visibleWhitespace } from './logic';
import { debounce, h, need, prefersReducedMotion } from './dom';

export const DEFAULT_CORPUS = 'low lower lowest newer wider newest widest';
export const DEFAULT_ENCODE_TEXT = 'slowest newer';
const DEFAULT_TARGET = 12;
const MAX_MERGES = 50;
const MAX_CHIPS = 800;
const TABLE_ROWS = 8;
const STEP_MS = 280;
const TINTS = 5;

const SVG_NS = 'http://www.w3.org/2000/svg';
function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}, ...kids: (SVGElement | string)[]): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  for (const kid of kids) node.append(kid);
  return node;
}

export function initBpe(root: HTMLElement): void {
  const corpusEl = need<HTMLTextAreaElement>(root, '#bpe-corpus');
  const corpusMeta = need<HTMLElement>(root, '#bpe-corpus-meta');
  const sliderEl = need<HTMLInputElement>(root, '#bpe-merges');
  const sliderOut = need<HTMLOutputElement>(root, '#bpe-merges-out');
  const stepBtn = need<HTMLButtonElement>(root, '#bpe-step');
  const runBtn = need<HTMLButtonElement>(root, '#bpe-run');
  const resetBtn = need<HTMLButtonElement>(root, '#bpe-reset');
  const statusEl = need<HTMLElement>(root, '#bpe-status');
  const seqEl = need<HTMLOListElement>(root, '#bpe-seq');
  const seqNote = need<HTMLElement>(root, '#bpe-seq-note');
  const stepsEl = need<HTMLElement>(root, '#bpe-k');
  const statVocab = need<HTMLElement>(root, '#bpe-vocab');
  const statTokens = need<HTMLElement>(root, '#bpe-tokens');
  const statRatio = need<HTMLElement>(root, '#bpe-ratio');
  const chartEl = need<HTMLElement>(root, '#bpe-chart');
  const tableBody = need<HTMLTableSectionElement>(root, '#bpe-pairs');
  const tableNote = need<HTMLElement>(root, '#bpe-pairs-note');
  const mergesEl = need<HTMLOListElement>(root, '#bpe-merge-list');
  const mergesEmpty = need<HTMLElement>(root, '#bpe-merge-empty');
  const encodeIn = need<HTMLInputElement>(root, '#bpe-encode-in');
  const encodeEl = need<HTMLOListElement>(root, '#bpe-encode-out');
  const encodeMeta = need<HTMLElement>(root, '#bpe-encode-meta');

  const state = { corpus: DEFAULT_CORPUS, target: DEFAULT_TARGET, steps: 0 };
  let model: BpeModel;
  let vocab: number[][];
  let byteCount = 0;
  let running = false;
  let timer = 0;
  let onScreen = true;

  const limit = (): number => Math.min(state.target, model.merges.length);

  function retrain(): void {
    model = trainBpe(state.corpus, MAX_MERGES);
    vocab = buildVocab(model.merges);
    byteCount = model.seqs[0].length;
    state.steps = 0;
  }

  const label = (id: number): string => visibleWhitespace(tokenLabel(vocab[id]));

  // ---------- pieces ----------

  function chip(id: number, extra = ''): HTMLLIElement {
    const li = h('li', { class: `${id < BYTE_VOCAB ? 'tk raw' : 'tk'} ${extra}`.trim() }, h('span', { class: 't' }, label(id)), h('span', { class: 'i' }, String(id)));
    li.dataset.c = String(id < BYTE_VOCAB ? 0 : (id - BYTE_VOCAB) % TINTS);
    li.setAttribute('aria-label', `${id < BYTE_VOCAB ? 'byte' : 'merged token'} ${id}, text "${label(id)}"`);
    return li;
  }

  function renderSequence(): void {
    const seq = model.seqs[state.steps];
    const freshId = state.steps > 0 ? BYTE_VOCAB + state.steps - 1 : -1;
    const next = state.steps < limit() ? model.merges[state.steps] : null;
    const mark = new Uint8Array(seq.length);
    if (next) {
      for (let i = 0; i + 1 < seq.length; ) {
        if (seq[i] === next.a && seq[i + 1] === next.b) {
          mark[i] = 1;
          mark[i + 1] = 2;
          i += 2;
        } else i += 1;
      }
    }
    const shown = Math.min(seq.length, MAX_CHIPS);
    const frag = document.createDocumentFragment();
    for (let i = 0; i < shown; i++) {
      const classes = [seq[i] === freshId ? 'fresh' : '', mark[i] ? 'pending' : ''].filter(Boolean).join(' ');
      frag.append(chip(seq[i], classes));
    }
    seqEl.replaceChildren(frag);
    seqNote.hidden = seq.length <= shown;
    if (seq.length > shown) seqNote.textContent = `Showing the first ${shown} of ${seq.length} tokens.`;
    stepsEl.textContent = String(state.steps);
  }

  function renderTable(): void {
    const seq = model.seqs[state.steps];
    const pairs = countPairs(seq).slice(0, TABLE_ROWS);
    const canMerge = state.steps < limit();
    tableBody.replaceChildren(
      ...pairs.map((p, i) => {
        const chosen = canMerge && i === 0;
        const tied = i > 0 && p.count === pairs[0].count;
        const pairCell = h('td', { class: 'pair' }, h('span', { class: 'pc' }, label(p.a), h('sub', {}, String(p.a))), ' + ', h('span', { class: 'pc' }, label(p.b), h('sub', {}, String(p.b))));
        const tr = h('tr', { class: chosen ? 'chosen' : '' }, h('td', { class: 'rank' }, String(i + 1)), pairCell, h('td', { class: 'r' }, String(p.count)), h('td', {}, chosen ? h('span', { class: 'tag next' }, 'merged next') : canMerge && tied ? h('span', { class: 'tag' }, 'tie') : null));
        return tr;
      }),
    );
    if (!pairs.length) tableBody.append(h('tr', {}, h('td', { attrs: { colspan: '4' }, class: 'muted' }, 'No pairs left: the corpus is one token or empty.')));
    tableNote.textContent = canMerge
      ? 'Ties go to the smallest pair of ids. The merge replaces every non-overlapping occurrence, left to right.'
      : model.merges.length < state.target
        ? 'No pair occurs twice, so training stops. A merge that happens once would only memorize the corpus.'
        : 'The merge limit is reached. Raise the slider to learn more.';
  }

  function renderMerges(): void {
    const done = model.merges.slice(0, state.steps);
    mergesEmpty.hidden = done.length > 0;
    mergesEl.hidden = done.length === 0;
    mergesEl.replaceChildren(
      ...done.map((m, i) =>
        h(
          'li',
          { class: i === done.length - 1 ? 'latest' : '' },
          h('span', { class: 'mid' }, String(m.id)),
          h('span', { class: 'eq' }, h('span', { class: 'pc' }, label(m.a)), ' + ', h('span', { class: 'pc' }, label(m.b)), ' → ', h('span', { class: 'pc res' }, label(m.id))),
          h('span', { class: 'cnt' }, `×${m.count}`),
        ),
      ),
    );
    if (done.length) mergesEl.scrollTop = mergesEl.scrollHeight;
  }

  function ratioAt(k: number): number {
    return bytesPerToken(byteCount, model.seqs[k].length);
  }

  function renderStats(): void {
    const len = model.seqs[state.steps].length;
    statVocab.textContent = String(BYTE_VOCAB + state.steps);
    statTokens.textContent = String(len);
    statRatio.textContent = len ? ratioAt(state.steps).toFixed(2) : '–';
  }

  function renderChart(): void {
    const W = 320;
    const H = 132;
    const L = 40;
    const R = 14;
    const T = 10;
    const B = 26;
    const n = Math.max(1, limit());
    const values = Array.from({ length: n + 1 }, (_, k) => (k < model.seqs.length ? ratioAt(k) : 1));
    const top = Math.max(1.5, Math.ceil(Math.max(...values) * 2) / 2);
    const x = (k: number) => L + (k / n) * (W - L - R);
    const y = (v: number) => T + (1 - (v - 1) / (top - 1)) * (H - T - B);
    const line = (from: number, to: number) => values.slice(from, to + 1).map((v, i) => `${x(from + i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
    const now = Math.min(state.steps, n);
    const mid = (1 + top) / 2;

    const chart = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'bpe-svg', 'aria-label': `Bytes per token over ${n} merges. Now ${values[now].toFixed(2)} after ${now} merges, heading to ${values[n].toFixed(2)}.` });
    for (const v of [1, mid, top]) {
      chart.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y(v), y2: y(v) }), svg('text', { class: 'tick', x: L - 6, y: y(v) + 3.5, 'text-anchor': 'end' }, v.toFixed(1)));
    }
    chart.append(svg('text', { class: 'tick', x: L, y: H - 8, 'text-anchor': 'start' }, '0'), svg('text', { class: 'tick', x: W - R, y: H - 8, 'text-anchor': 'end' }, `${n} merges`));
    if (now < n) chart.append(svg('polyline', { class: 'ghost', points: line(now, n) }));
    chart.append(svg('polyline', { class: 'solid', points: line(0, now) }), svg('circle', { class: 'now', cx: x(now), cy: y(values[now]), r: 4 }));
    chartEl.replaceChildren(chart);
  }

  function renderButtons(): void {
    const atEnd = state.steps >= limit();
    stepBtn.disabled = atEnd || running;
    runBtn.disabled = atEnd && !running;
    runBtn.textContent = running ? 'Pause' : 'Run to end';
    runBtn.setAttribute('aria-pressed', String(running));
    resetBtn.disabled = state.steps === 0 && !running;
    sliderOut.textContent = String(state.target);
  }

  function renderEncode(): void {
    const merges = model.merges.slice(0, state.steps);
    const ids = encodeBpe(encodeIn.value, merges);
    const bytes = new TextEncoder().encode(encodeIn.value).length;
    const shown = Math.min(ids.length, MAX_CHIPS);
    encodeEl.replaceChildren(...ids.slice(0, shown).map((id) => chip(id)));
    encodeMeta.textContent = ids.length
      ? `${ids.length} ${ids.length === 1 ? 'token' : 'tokens'} from ${bytes} ${bytes === 1 ? 'byte' : 'bytes'}${state.steps === 0 ? '. No merges yet, so every byte is its own token.' : ` using ${state.steps} ${state.steps === 1 ? 'merge' : 'merges'}.`}`
      : 'Type some text to encode it.';
  }

  function setStatus(message: string): void {
    statusEl.textContent = message;
  }

  function describeState(): string {
    const k = state.steps;
    const len = model.seqs[k].length;
    const finished = k >= limit();
    const why = finished && model.merges.length < state.target ? ' No pair occurs twice, so training stops here.' : '';
    if (k === 0) {
      return limit() === 0
        ? 'Nothing to merge: no pair of bytes occurs twice in this corpus.'
        : `${len} bytes, ${len} tokens. Press Step to learn the first merge.`;
    }
    const m = model.merges[k - 1];
    return `Merge ${k}: “${label(m.a)}” + “${label(m.b)}” → ${m.id}, found ${m.count} times. ${len} tokens left.${finished ? ` Done.${why}` : ''}`;
  }

  function renderAll(): void {
    renderSequence();
    renderTable();
    renderMerges();
    renderStats();
    renderChart();
    renderButtons();
    renderEncode();
    corpusMeta.textContent = `${byteCount} ${byteCount === 1 ? 'byte' : 'bytes'}`;
    if (!running) setStatus(describeState());
  }

  // ---------- run / step / reset ----------

  function stopRun(): void {
    window.clearTimeout(timer);
    running = false;
    statusEl.setAttribute('aria-live', 'polite');
  }

  function step(): void {
    if (state.steps >= limit()) return;
    state.steps += 1;
    renderAll();
  }

  function tick(): void {
    timer = window.setTimeout(() => {
      if (document.hidden || !onScreen) {
        stopRun();
        renderAll();
        return;
      }
      step();
      if (state.steps >= limit()) {
        stopRun();
        renderAll();
      } else tick();
    }, STEP_MS);
  }

  function run(): void {
    if (running) {
      stopRun();
      renderAll();
      return;
    }
    if (state.steps >= limit()) return;
    if (prefersReducedMotion()) {
      state.steps = limit();
      renderAll();
      return;
    }
    running = true;
    statusEl.setAttribute('aria-live', 'off');
    step();
    if (state.steps >= limit()) {
      stopRun();
      renderAll();
    } else tick();
  }

  stepBtn.addEventListener('click', step);
  runBtn.addEventListener('click', run);
  resetBtn.addEventListener('click', () => {
    stopRun();
    state.steps = 0;
    renderAll();
  });

  sliderEl.addEventListener('input', () => {
    state.target = Number(sliderEl.value);
    if (state.steps > limit()) state.steps = limit();
    renderAll();
  });

  const onCorpus = debounce(() => {
    stopRun();
    state.corpus = corpusEl.value;
    retrain();
    renderAll();
  }, 80);
  corpusEl.addEventListener('input', onCorpus);
  encodeIn.addEventListener('input', debounce(renderEncode, 80));

  // Pause the animation when the lab leaves the screen or the tab is hidden.
  new IntersectionObserver((entries) => {
    onScreen = entries.some((e) => e.isIntersecting);
  }).observe(root);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && running) {
      stopRun();
      renderAll();
    }
  });

  // ---------- start ----------

  corpusEl.value = state.corpus;
  sliderEl.value = String(state.target);
  encodeIn.value = DEFAULT_ENCODE_TEXT;
  retrain();
  renderAll();
}
