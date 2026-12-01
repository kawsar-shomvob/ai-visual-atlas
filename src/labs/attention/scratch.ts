// Attention lab, "From scratch" mode: state, rendering and events.
import {
  D_MODEL,
  DEFAULT_SENTENCE,
  DK_MAX,
  DK_MIN,
  MAX_TOKENS,
  embed,
  entropyBits,
  fmt,
  hash32,
  maxAbs,
  maxWeight,
  meanMaxWeight,
  multiHead,
  saturationCurve,
  shape,
  tokenize,
  type Matrix,
  type SaturationPoint,
} from './logic';
import { esc, heatHTML, miniMapHTML, tokenHTML } from './heatmap';
import { drawArcs, revealFocus, sentenceHTML } from './sentence';

interface State {
  text: string;
  seed: number;
  dk: number;
  heads: number;
  scale: boolean;
  causal: boolean;
  focus: number;
  head: number;
}

const DEFAULTS: State = {
  text: DEFAULT_SENTENCE,
  seed: 1,
  dk: 4,
  heads: 1,
  scale: true,
  causal: false,
  focus: tokenize(DEFAULT_SENTENCE).tokens.indexOf('it'),
  head: 0,
};

/** Numbers are printed in a matrix when each head has at most this many columns. */
const NUMBER_COLS = 8;
/** Above that, a matrix is drawn as colour only and shows at most this many columns per block. */
const THIN_COLS = 12;

const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const times = '\u00d7';
const dims = (M: Matrix) => {
  const [r, c] = shape(M);
  return `${r} ${times} ${c}`;
};

export const nextSeed = (s: number): number => hash32('reshuffle', s) % 100000;

function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

export function initScratch(): void {
  const s: State = { ...DEFAULTS };

  const el = {
    text: $<HTMLInputElement>('atl-text'),
    count: $('atl-count'),
    seed: $<HTMLInputElement>('atl-seed'),
    shuffle: $('atl-shuffle'),
    dk: $<HTMLInputElement>('atl-dk'),
    dkOut: $('atl-dk-out'),
    dkHint: $('atl-dk-hint'),
    heads: $('atl-heads'),
    scale: $<HTMLInputElement>('atl-scale'),
    causal: $<HTMLInputElement>('atl-causal'),
    causal2: $<HTMLInputElement>('atl-causal-2'),
    reset: $('atl-reset'),
    stats: $('atl-stats'),
    steps: $('atl-steps'),
    headbar: $('atl-headbar'),
    weights: $<HTMLDetailsElement>('atl-weights'),
    empty: $('atl-empty'),
  };

  let lastFocus = -1;
  let satKey = '';
  let satCurve: SaturationPoint[] = [];
  let raf = 0;

  const schedule = () => {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      render();
    });
  };

  // ----- controls -> state -----
  let typing = 0;
  el.text.addEventListener('input', () => {
    window.clearTimeout(typing);
    typing = window.setTimeout(() => {
      s.text = el.text.value;
      schedule();
    }, 120);
  });
  el.seed.addEventListener('input', () => {
    const v = Math.floor(Number(el.seed.value));
    if (Number.isFinite(v) && v >= 0) {
      s.seed = Math.min(v, 999999);
      schedule();
    }
  });
  el.shuffle.addEventListener('click', () => {
    s.seed = nextSeed(s.seed);
    el.seed.value = String(s.seed);
    schedule();
  });
  el.dk.addEventListener('input', () => {
    s.dk = Number(el.dk.value);
    schedule();
  });
  el.heads.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-heads]');
    if (!b) return;
    s.heads = Number(b.dataset.heads);
    s.head = Math.min(s.head, s.heads - 1);
    schedule();
  });
  el.scale.addEventListener('change', () => {
    s.scale = el.scale.checked;
    schedule();
  });
  const onCausal = (src: HTMLInputElement) => () => {
    s.causal = src.checked;
    schedule();
  };
  el.causal.addEventListener('change', onCausal(el.causal));
  el.causal2.addEventListener('change', onCausal(el.causal2));
  el.reset.addEventListener('click', () => {
    Object.assign(s, DEFAULTS);
    el.text.value = s.text;
    el.seed.value = String(s.seed);
    el.dk.value = String(s.dk);
    el.scale.checked = s.scale;
    schedule();
  });

  el.weights.addEventListener('toggle', schedule);

  // Row buttons, token chips, head selectors: one delegated listener.
  el.steps.addEventListener('click', (e) => {
    const t = e.target as HTMLElement;
    const row = t.closest<HTMLElement>('[data-row]');
    if (row && row.dataset.row !== undefined) {
      s.focus = Number(row.dataset.row);
      schedule();
      return;
    }
    const head = t.closest<HTMLElement>('[data-head]');
    if (head && head.dataset.head !== undefined) {
      s.head = Number(head.dataset.head);
      schedule();
    }
  });

  // ----- slots -----
  // Slot updates are queued during render and written together: reading scroll positions
  // between writes would force a layout of every table each time.
  const pending: [string, string][] = [];
  const setSlot = (id: string, html: string) => {
    pending.push([id, html]);
  };
  const flushSlots = () => {
    const slots = pending.map(([id]) => $(id));
    const saved = slots.map((slot) => Array.from(slot.querySelectorAll<HTMLElement>('[data-scroll]')).map((n) => n.scrollLeft));
    pending.forEach(([, html], i) => {
      slots[i].innerHTML = html;
    });
    slots.forEach((slot, i) =>
      slot.querySelectorAll<HTMLElement>('[data-scroll]').forEach((n, j) => {
        if (saved[i][j]) n.scrollLeft = saved[i][j];
      }),
    );
    pending.length = 0;
  };

  const markScrollable = () => {
    el.steps.querySelectorAll<HTMLElement>('[data-scroll]').forEach((n) => {
      if (n.scrollWidth > n.clientWidth + 1) n.tabIndex = 0;
      else n.removeAttribute('tabindex');
    });
  };

  const layoutPass = () => {
    el.steps.querySelectorAll<HTMLElement>('[data-arcs]').forEach(drawArcs);
    markScrollable();
  };
  new ResizeObserver(layoutPass).observe(el.steps);

  // ----- render -----
  function render() {
    const activeKey = (document.activeElement as HTMLElement | null)?.dataset?.key;

    // Controls that depend on state.
    el.dkOut.textContent = String(s.dk);
    el.dk.setAttribute('aria-valuetext', `${s.dk}`);
    el.dkHint.innerHTML = s.scale
      ? `Scores are divided by \u221a${s.dk} = ${fmt(Math.sqrt(s.dk), 2)}.`
      : 'Scores are not divided. They grow with d<sub>k</sub>.';
    el.causal.checked = s.causal;
    el.causal2.checked = s.causal;
    el.scale.checked = s.scale;
    el.heads.querySelectorAll<HTMLButtonElement>('button[data-heads]').forEach((b) => {
      b.setAttribute('aria-pressed', String(Number(b.dataset.heads) === s.heads));
    });

    const tk = tokenize(s.text);
    const tokens = tk.tokens;
    const T = tokens.length;
    el.count.textContent = tk.truncated
      ? `${MAX_TOKENS} of ${tk.total} tokens. The rest is dropped.`
      : `${T} of ${MAX_TOKENS} tokens`;
    el.steps.toggleAttribute('data-empty', T === 0);
    el.empty.hidden = T !== 0;
    if (T === 0) {
      el.stats.innerHTML = '<p class="small muted">Type a sentence to start.</p>';
      return;
    }
    s.focus = Math.max(0, Math.min(s.focus, T - 1));
    s.head = Math.max(0, Math.min(s.head, s.heads - 1));

    const X = embed(tokens, s.seed);
    const mh = multiHead(X, s.heads, { dk: s.dk, scale: s.scale, causal: s.causal, seed: s.seed });
    const h = mh.heads[s.head];
    const A = h.weights;
    const thin = s.dk > NUMBER_COLS;
    const showCols = thin ? Math.min(s.dk, THIN_COLS) : s.dk;
    const cut = (M: Matrix) => (showCols < s.dk ? M.map((r) => r.slice(0, showCols)) : M);
    const trimNote = showCols < s.dk ? `first ${showCols} of ${s.dk} columns, ` : '';
    const colsOf = (n: number) => range(n).map((i) => String(i + 1));

    // Head selector.
    el.headbar.hidden = s.heads === 1;
    if (s.heads > 1) {
      el.headbar.querySelector('[data-head-buttons]')!.innerHTML = range(s.heads)
        .map((i) => `<button type="button" data-head="${i}" aria-pressed="${i === s.head}">${i + 1}</button>`)
        .join('');
    }

    // 1. embeddings
    $('atl-t1').textContent = dims(X);
    setSlot(
      'atl-s1',
      heatHTML({ key: 's1', label: `X, ${dims(X)}. One row per token.`, rows: tokens, cols: colsOf(D_MODEL), cells: X, kind: 'diverging', vmax: maxAbs(X), corner: 'token', name: 'X' }) +
        `<p class="fig"><b>Fig. 1</b> Embeddings X, ${dims(X)}. Scale \u00b1${fmt(maxAbs(X), 2)}</p>`,
    );

    // 2. Q, K, V
    const qkv = tokens.map((_, i) => [...cut([h.Q[i]])[0], ...cut([h.K[i]])[0], ...cut([h.V[i]])[0]]);
    const qkvMax = Math.max(maxAbs(h.Q), maxAbs(h.K), maxAbs(h.V));
    const blockCols = colsOf(showCols);
    $('atl-t2').textContent = `each ${dims(h.Q)}`;
    setSlot(
      'atl-s2',
      heatHTML({
        key: 's2',
        label: `Q, K and V for head ${s.head + 1}, each ${dims(h.Q)}${thin ? `, colour only, ${trimNote}` : ''}`,
        rows: tokens,
        cols: [...blockCols, ...blockCols, ...blockCols],
        groups: [
          { label: 'Q \u00b7 queries', span: showCols },
          { label: 'K \u00b7 keys', span: showCols },
          { label: 'V \u00b7 values', span: showCols },
        ],
        cells: qkv,
        kind: 'diverging',
        vmax: qkvMax,
        numbers: !thin,
        corner: 'token',
        name: 'QKV',
      }) +
        `<p class="fig"><b>Fig. 2</b> Queries, keys and values for ${s.heads > 1 ? `head ${s.head + 1}` : 'the head'}, each ${dims(h.Q)}. ${
          thin
            ? `Colour only, ${trimNote}because d<sub>k</sub> is above ${NUMBER_COLS}. Hover for a value. Scale \u00b1${fmt(qkvMax, 2)}`
            : `Scale \u00b1${fmt(qkvMax, 2)}`
        }</p>`,
    );
    // The weight matrices are only built while the details element is open.
    if (el.weights.open) {
      const Wfull = range(D_MODEL).map((i) => [...h.Wq[i], ...h.Wk[i], ...h.Wv[i]]);
      const W = range(D_MODEL).map((i) => [...h.Wq[i].slice(0, showCols), ...h.Wk[i].slice(0, showCols), ...h.Wv[i].slice(0, showCols)]);
      setSlot(
        'atl-s2w',
        heatHTML({
          key: 's2w',
          label: `Weight matrices Wq, Wk and Wv, each ${D_MODEL} ${times} ${s.dk}`,
          rows: colsOf(D_MODEL),
          cols: [...blockCols, ...blockCols, ...blockCols],
          groups: [{ label: 'Wq', span: showCols }, { label: 'Wk', span: showCols }, { label: 'Wv', span: showCols }],
          cells: W,
          kind: 'diverging',
          vmax: maxAbs(Wfull),
          numbers: !thin,
          rowButtons: false,
          tokenRows: false,
          corner: 'input',
          name: 'W',
        }) + (thin ? `<p class="fig"><b>Fig. 2b</b> Weights, ${trimNote}colour only</p>` : `<p class="fig"><b>Fig. 2b</b> Weights Wq, Wk and Wv, each ${D_MODEL} ${times} ${s.dk}</p>`),
      );
    }

    // 3. scores
    const sc = h.scores;
    $('atl-eq3').innerHTML = s.scale ? `scores = Q K<sup>T</sup> \u00f7 \u221ad<sub>k</sub> = Q K<sup>T</sup> \u00f7 ${fmt(Math.sqrt(s.dk), 2)}` : 'scores = Q K<sup>T</sup> (not scaled)';
    $('atl-t3').textContent = dims(sc);
    setSlot(
      'atl-s3',
      heatHTML({
        key: 's3',
        label: `Scores, ${dims(sc)}. Row is the query token, column is the key token.`,
        rows: tokens,
        cols: tokens,
        tokenCols: true,
        cells: sc,
        kind: 'diverging',
        vmax: maxAbs(sc),
        focus: s.focus,
        corner: 'query \u2193 key \u2192',
      }) +
        `<p class="fig"><b>Fig. 3</b> Scores. Largest magnitude ${fmt(maxAbs(sc), 2)}${s.scale ? '' : ', with no scaling'}</p>` +
        workedCell(tokens, h.Q, h.K, h.raw, sc, s.focus, s.dk, s.scale),
    );

    const key = `${tokens.join('\u0001')}|${s.seed}|${s.causal}`;
    if (key !== satKey) {
      satKey = key;
      satCurve = saturationCurve(X, { seed: s.seed, causal: s.causal });
    }
    setSlot('atl-s3c', chartHTML(satCurve, s.dk));

    // 4. mask
    $('atl-t4').textContent = s.causal ? 'causal' : 'off';
    $('atl-mask-note').textContent = s.causal
      ? 'Each token sees itself and the tokens before it. A dash marks a hidden score.'
      : 'The mask is off. Every token can see every token, so nothing is hidden.';
    setSlot(
      'atl-s4',
      heatHTML({
        key: 's4',
        label: `Scores after the mask, ${dims(sc)}. A dash marks a hidden score.`,
        rows: tokens,
        cols: tokens,
        tokenCols: true,
        cells: h.masked,
        kind: 'diverging',
        vmax: maxAbs(sc),
        focus: s.focus,
        corner: 'query \u2193 key \u2192',
      }) + `<p class="fig"><b>Fig. 4</b> ${s.causal ? 'Scores with future keys hidden' : 'Scores, unchanged because the mask is off'}</p>`,
    );

    // 5. softmax
    $('atl-t5').textContent = dims(A);
    setSlot(
      'atl-s5',
      heatHTML({
        key: 's5',
        label: `Attention weights A, ${dims(A)}. Each row sums to 1.`,
        rows: tokens,
        cols: tokens,
        tokenCols: true,
        cells: A,
        kind: 'sequential',
        vmax: 1,
        sums: true,
        focus: s.focus,
        corner: 'query \u2193 key \u2192',
      }) + `<p class="fig"><b>Fig. 5a</b> Attention weights A. Every row sums to 1.00</p>`,
    );

    const hidden = tokens.map((_, j) => s.causal && j > s.focus);
    setSlot(
      'atl-s5v',
      `<p class="fig"><b>Fig. 5b</b> Where <span class="mono atl-focus-name">${tokenHTML(tokens[s.focus])}</span> looks. Arc width and opacity follow the weight</p>` +
        sentenceHTML({ tokens, weights: A[s.focus], hidden, focus: s.focus }, 'sv'),
    );

    setSlot(
      'atl-s5h',
      s.heads === 1
        ? ''
        : `<p class="fig"><b>Fig. 5c</b> All ${s.heads} heads, same sentence, different random weights. Select one to read its numbers</p>` +
            `<div class="atl-minis">${mh.heads
              .map(
                (hr, i) =>
                  `<button type="button" class="atl-mini" data-head="${i}" data-key="mini-${i}" aria-pressed="${i === s.head}" aria-label="Head ${i + 1} attention map">` +
                  `${miniMapHTML(hr.weights, { causal: s.causal, focus: s.focus })}<span class="mono">Head ${i + 1}</span></button>`,
              )
              .join('')}</div>`,
    );

    // 6. output
    const Z = h.out;
    $('atl-t6').textContent = dims(Z);
    setSlot(
      'atl-s6',
      heatHTML({
        key: 's6',
        label: `Output Z, ${dims(Z)}${thin ? `, colour only, ${trimNote}` : ''}`,
        rows: tokens,
        cols: colsOf(showCols),
        cells: cut(Z),
        kind: 'diverging',
        vmax: maxAbs(Z),
        numbers: !thin,
        focus: s.focus,
        corner: 'token',
        name: 'Z',
      }) + `<p class="fig"><b>Fig. 6</b> Output Z, ${dims(Z)}. ${thin ? `Colour only, ${trimNote}because d<sub>k</sub> is above ${NUMBER_COLS}. ` : ''}Scale \u00b1${fmt(maxAbs(Z), 2)}</p>`,
    );
    const [, cc] = shape(mh.concat);
    $('atl-s6c').innerHTML =
      s.heads === 1
        ? `One head: Z is ${dims(Z)}. A final matrix Wo (${s.dk} ${times} ${D_MODEL}) maps it back to ${T} ${times} ${D_MODEL}, the shape of X.`
        : `${s.heads} heads give ${s.heads} outputs of ${dims(Z)}. Concatenated side by side they make <b class="mono">${T} ${times} ${cc}</b> (${s.heads} ${times} ${s.dk} columns). A final matrix Wo (${cc} ${times} ${D_MODEL}) maps that back to ${T} ${times} ${D_MODEL}.`;

    flushSlots();

    // Rail stats (live region).
    const visible = A[s.focus].filter((_, j) => !hidden[j]);
    const mx = maxWeight(visible);
    const H = entropyBits(visible);
    const Hmax = Math.log2(Math.max(1, visible.length));
    const mean = meanMaxWeight(A);
    const verdict =
      visible.length === 1
        ? 'Only one token is visible, so its weight is 1.'
        : mx >= 0.95
          ? 'Saturated: one token takes nearly all the weight.'
          : mx >= 0.6
            ? 'Peaked: one token dominates.'
            : 'Spread over several tokens.';
    el.stats.innerHTML =
      `<p class="atl-stats-h">Row for <span class="mono">${tokenHTML(tokens[s.focus])}</span>${s.heads > 1 ? `, head ${s.head + 1}` : ''}</p>` +
      `<dl class="atl-dl"><div><dt>Largest weight</dt><dd class="mono num">${fmt(mx, 2)}</dd></div>` +
      `<div><dt>Entropy</dt><dd class="mono num">${fmt(H, 2)} of ${fmt(Hmax, 2)} bits</dd></div>` +
      `<div><dt>Mean largest weight, all rows</dt><dd class="mono num">${fmt(mean, 2)}</dd></div></dl>` +
      `<p class="small muted">${verdict}</p>`;

    // Restore focus lost by redrawing.
    if (activeKey) {
      const again = el.steps.querySelector<HTMLElement>(`[data-key="${CSS.escape(activeKey)}"]`);
      if (again && document.activeElement !== again) again.focus({ preventScroll: true });
    }
    layoutPass();
    if (s.focus !== lastFocus) {
      lastFocus = s.focus;
      el.steps.querySelectorAll<HTMLElement>('[data-arcs]').forEach(revealFocus);
    }
  }

  el.text.value = s.text;
  el.seed.value = String(s.seed);
  el.dk.min = String(DK_MIN);
  el.dk.max = String(DK_MAX);
  el.dk.value = String(s.dk);
  render();
}

/** Mean largest weight against d_k, scaled and not scaled. */
function chartHTML(curve: SaturationPoint[], dk: number): string {
  const W = 340, H = 156, L = 36, R = 12, T = 12, B = 28;
  const x = (d: number) => L + ((d - DK_MIN) / (DK_MAX - DK_MIN)) * (W - L - R);
  const y = (v: number) => T + (1 - v) * (H - T - B);
  const line = (k: 'scaled' | 'unscaled') => curve.map((p, i) => `${i ? 'L' : 'M'}${x(p.dk).toFixed(1)},${y(p[k]).toFixed(1)}`).join('');
  const cur = curve.find((p) => p.dk === dk) ?? curve[0];
  const grid = [0, 0.5, 1]
    .map((v) => `<line class="g" x1="${L}" x2="${W - R}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}"/><text x="${L - 6}" y="${(y(v) + 3.5).toFixed(1)}" text-anchor="end">${v === 0 ? '0' : v.toFixed(1)}</text>`)
    .join('');
  const xt = [2, 16, 32, 48, 64]
    .map((d) => `<text x="${x(d).toFixed(1)}" y="${H - 10}" text-anchor="middle">${d}</text>`)
    .join('');
  const label = `Mean largest attention weight as d_k grows from ${DK_MIN} to ${DK_MAX}. With scaling it stays near ${fmt(curve[curve.length - 1].scaled, 2)}. Without scaling it rises to ${fmt(curve[curve.length - 1].unscaled, 2)}.`;
  return (
    `<div class="atl-chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">${grid}${xt}` +
    `<text x="${(L + (W - L - R) / 2).toFixed(1)}" y="${H}" text-anchor="middle">d<tspan dy="2.5" font-size="8.5">k</tspan></text>` +
    `<line class="cur" x1="${x(dk).toFixed(1)}" x2="${x(dk).toFixed(1)}" y1="${T}" y2="${H - B}"/>` +
    `<path class="l-pos" d="${line('scaled')}"/><path class="l-neg" d="${line('unscaled')}"/>` +
    `<circle class="d-pos" cx="${x(dk).toFixed(1)}" cy="${y(cur.scaled).toFixed(1)}" r="4"/>` +
    `<circle class="d-neg" cx="${x(dk).toFixed(1)}" cy="${y(cur.unscaled).toFixed(1)}" r="4"/></svg>` +
    `<ul class="atl-key"><li><i class="k-pos"></i>Divided by \u221ad<sub>k</sub>: <span class="mono num">${fmt(cur.scaled, 2)}</span></li>` +
    `<li><i class="k-neg"></i>Not divided: <span class="mono num">${fmt(cur.unscaled, 2)}</span></li></ul></div>` +
    `<p class="fig"><b>Fig. 3b</b> Mean largest weight over all rows, head 1, as d<sub>k</sub> grows. The dots mark d<sub>k</sub> = ${dk}</p>`
  );
}


/** One cell of the score matrix written out: the focused query against the key it scores highest. */
function workedCell(tokens: string[], Q: Matrix, K: Matrix, raw: Matrix, scores: Matrix, i: number, dk: number, scale: boolean): string {
  const row = scores[i];
  let j = 0;
  for (let c = 1; c < row.length; c++) if (row[c] > row[j]) j = c;
  const terms = Q[i].map((q, c) => `(${fmt(q, 2)} ${times} ${fmt(K[j][c], 2)})`);
  const shown = terms.slice(0, 4).join(' + ');
  const more = terms.length > 4 ? ` + \u2026 ${terms.length - 4} more terms` : '';
  const div = scale ? `, then \u00f7 \u221a${dk} = <b>${fmt(row[j], 2)}</b>` : '';
  return (
    `<p class="atl-worked"><b>One cell by hand.</b> Query <span class="mono">${tokenHTML(tokens[i])}</span> against key <span class="mono">${tokenHTML(tokens[j])}</span>, its highest score. ` +
    `<span class="mono">q \u00b7 k = ${shown}${more} = ${scale ? fmt(raw[i][j], 2) : `<b>${fmt(raw[i][j], 2)}</b>`}${div}</span></p>`
  );
}
