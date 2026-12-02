// Attention lab, "Real GPT-2 heads" mode: maps saved from a real GPT-2 small run (scripts/attention-gpt2.py).
import { url } from '../../lib/url';
import { decodeCausalHead, entropyBits, fmt, maxWeight, type Matrix } from './logic';
import { esc, heatHTML, miniMapHTML, tokenHTML } from './heatmap';
import { drawArcs, revealFocus, sentenceHTML } from './sentence';

interface HeadRef {
  layer: number;
  head: number;
  score: number;
}

interface Highlight {
  kind: string;
  label: string;
  about: string;
  prompt?: string;
  pairs?: string[][];
  heads: HeadRef[];
}

interface Gpt2Prompt {
  id: string;
  label: string;
  text: string;
  tokens: string[];
  attn: number[][][];
}

interface Gpt2Data {
  meta: { model: string; layers: number; heads: number; script: string; generated: string; versions: Record<string, string>; method: string; encoding: string };
  highlights: Highlight[];
  prompts: Gpt2Prompt[];
}

const DATA_URL = url('/data/attention/gpt2-heads.json');

function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

export async function initGpt2(): Promise<void> {
  const main = $('g2-main');
  const controls = $('g2-controls');
  main.setAttribute('aria-busy', 'true');

  let data: Gpt2Data;
  try {
    const res = await fetch(DATA_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = (await res.json()) as Gpt2Data;
  } catch (err) {
    main.removeAttribute('aria-busy');
    $('g2-status').innerHTML =
      `<p><b>Could not load the GPT-2 maps.</b> ${esc(String(err instanceof Error ? err.message : err))}. ` +
      `<button type="button" class="btn sm" id="g2-retry">Try again</button></p>`;
    $('g2-status').hidden = false;
    $('g2-retry').addEventListener('click', () => {
      $('g2-status').hidden = true;
      void initGpt2();
    });
    return;
  }
  $('g2-status').hidden = true;
  main.removeAttribute('aria-busy');
  controls.hidden = false;
  main.hidden = false;

  const nLayers = data.meta.layers;
  const nHeads = data.meta.heads;
  const start = data.highlights[0]?.heads[0] ?? { layer: 0, head: 0, score: 0 };
  const s = { prompt: 0, layer: start.layer, head: start.head, focus: -1 };
  let lastFocus = -2;

  // Cache decoded maps.
  const cache = new Map<string, Matrix>();
  const mapOf = (p: number, layer: number, head: number): Matrix => {
    const key = `${p}:${layer}:${head}`;
    let m = cache.get(key);
    if (!m) {
      const pr = data.prompts[p];
      m = decodeCausalHead(pr.attn[layer][head], pr.tokens.length);
      cache.set(key, m);
    }
    return m;
  };
  /** Weights above the diagonal become -Infinity so the table prints a dash. */
  const withDashes = (m: Matrix): Matrix => m.map((r, i) => r.map((v, j) => (j > i ? -Infinity : v)));

  // ----- build controls that depend on data -----
  const promptList = $('g2-prompts');
  promptList.innerHTML = data.prompts
    .map(
      (p, i) =>
        `<label class="atl-opt"><input type="radio" name="g2-prompt" value="${i}"${i === s.prompt ? ' checked' : ''}><span class="mono">${esc(p.text)}</span></label>`,
    )
    .join('');

  const layerIn = $<HTMLInputElement>('g2-layer');
  const headIn = $<HTMLInputElement>('g2-head');
  layerIn.max = String(nLayers - 1);
  headIn.max = String(nHeads - 1);

  $('g2-notable').innerHTML = data.highlights
    .map(
      (h) =>
        `<div class="atl-notable"><p class="atl-notable-h" title="${esc(h.about)}">${esc(h.label)}</p><div class="atl-chips">${h.heads
          .slice(0, 2)
          .map(
            (r) =>
              `<button type="button" class="chip" data-pick="${r.layer}:${r.head}:${esc(h.prompt ?? '')}" aria-label="${esc(h.label)} head, layer ${r.layer}, head ${r.head}, score ${fmt(r.score, 2)}">` +
              `<span class="mono">L${r.layer} H${r.head}</span><span class="count">${fmt(r.score, 2)}</span></button>`,
          )
          .join('')}</div></div>`,
    )
    .join('');

  const m = data.meta;
  $('g2-source').innerHTML =
    `<b>${esc(m.model)}</b> (12 layers, 12 heads per layer). Run with PyTorch ${esc(m.versions.torch ?? '')} and transformers ${esc(m.versions.transformers ?? '')} by <code>${esc(m.script)}</code>, ${esc(m.generated)}. ` +
    `Weights are the real post-softmax attention, kept in thousandths.`;

  // ----- events -----
  promptList.addEventListener('change', (e) => {
    const t = e.target as HTMLInputElement;
    if (t.name === 'g2-prompt') {
      s.prompt = Number(t.value);
      s.focus = -1;
      render();
    }
  });
  layerIn.addEventListener('input', () => {
    s.layer = Number(layerIn.value);
    render();
  });
  headIn.addEventListener('input', () => {
    s.head = Number(headIn.value);
    render();
  });
  controls.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-pick]');
    if (!b?.dataset.pick) return;
    const [l, h, pid] = b.dataset.pick.split(':');
    s.layer = Number(l);
    s.head = Number(h);
    if (pid) {
      const idx = data.prompts.findIndex((p) => p.id === pid);
      if (idx >= 0 && idx !== s.prompt) {
        s.prompt = idx;
        s.focus = -1;
      }
    }
    render();
  });
  main.addEventListener('click', (e) => {
    const t = e.target as HTMLElement;
    const row = t.closest<HTMLElement>('[data-row]');
    if (row?.dataset.row !== undefined) {
      s.focus = Number(row.dataset.row);
      render();
      return;
    }
    const head = t.closest<HTMLElement>('[data-head]');
    if (head?.dataset.head !== undefined) {
      s.head = Number(head.dataset.head);
      render();
    }
  });

  const layout = () => {
    main.querySelectorAll<HTMLElement>('[data-arcs]').forEach(drawArcs);
    main.querySelectorAll<HTMLElement>('[data-scroll]').forEach((n) => {
      if (n.scrollWidth > n.clientWidth + 1) n.tabIndex = 0;
      else n.removeAttribute('tabindex');
    });
  };
  new ResizeObserver(layout).observe(main);

  // Queue slot writes and apply them together, so reading scroll positions never forces a layout between writes.
  const pending: [string, string][] = [];
  const setHTML = (id: string, html: string) => {
    pending.push([id, html]);
  };
  const flush = () => {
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

  function render() {
    const activeKey = (document.activeElement as HTMLElement | null)?.dataset?.key;
    const pr = data.prompts[s.prompt];
    const tokens = pr.tokens;
    const T = tokens.length;
    if (s.focus < 0 || s.focus >= T) s.focus = T - 1;
    const A = mapOf(s.prompt, s.layer, s.head);

    const radios = promptList.querySelectorAll<HTMLInputElement>('input[name="g2-prompt"]');
    radios.forEach((r, i) => (r.checked = i === s.prompt));
    layerIn.value = String(s.layer);
    headIn.value = String(s.head);
    $('g2-layer-out').textContent = String(s.layer);
    $('g2-head-out').textContent = String(s.head);
    $('g2-title').textContent = `Layer ${s.layer}, head ${s.head}`;
    $('g2-title-tag').textContent = `${T} ${'\u00d7'} ${T}`;
    controls.querySelectorAll<HTMLElement>('[data-pick]').forEach((b) => {
      const [l, h] = (b.dataset.pick ?? '').split(':');
      b.setAttribute('aria-pressed', String(Number(l) === s.layer && Number(h) === s.head));
    });

    setHTML(
      'g2-map',
      heatHTML({
        key: 'g2',
        label: `GPT-2 small, layer ${s.layer}, head ${s.head}, attention weights, ${T} by ${T}. Each row sums to 1.`,
        rows: tokens,
        cols: tokens,
        tokenCols: true,
        cells: withDashes(A),
        kind: 'sequential',
        vmax: 1,
        sums: true,
        focus: s.focus,
        corner: 'query \u2193 key \u2192',
      }) +
        `<p class="fig"><b>Fig. 7</b> Real attention weights. Layer ${s.layer}, head ${s.head}, prompt \u201c${esc(pr.text)}\u201d. A dash marks a later token, which GPT-2 cannot see</p>`,
    );

    const hidden = tokens.map((_, j) => j > s.focus);
    setHTML(
      'g2-view',
      `<p class="fig"><b>Fig. 8</b> Where <span class="mono atl-focus-name">${tokenHTML(tokens[s.focus])}</span> looks in this head</p>` +
        sentenceHTML({ tokens, weights: A[s.focus], hidden, focus: s.focus }, 'g2v'),
    );

    setHTML(
      'g2-minis',
      `<p class="fig"><b>Fig. 9</b> All ${nHeads} heads in layer ${s.layer}, same prompt. Select one to read its numbers</p>` +
        `<div class="atl-minis atl-minis-12">${range(nHeads)
          .map(
            (h) =>
              `<button type="button" class="atl-mini" data-head="${h}" data-key="g2m-${h}" aria-pressed="${h === s.head}" aria-label="Layer ${s.layer}, head ${h} attention map">` +
              `${miniMapHTML(mapOf(s.prompt, s.layer, h), { causal: true, focus: s.focus })}<span class="mono">H${h}</span></button>`,
          )
          .join('')}</div>`,
    );

    flush();

    const visible = A[s.focus].slice(0, s.focus + 1);
    const mx = maxWeight(visible);
    const top = visible.indexOf(mx);
    $('g2-stats').innerHTML =
      `<p class="atl-stats-h">Row for <span class="mono">${tokenHTML(tokens[s.focus])}</span></p>` +
      `<dl class="atl-dl"><div><dt>Largest weight</dt><dd class="mono num">${fmt(mx, 2)} on <span class="mono">${tokenHTML(tokens[top])}</span></dd></div>` +
      `<div><dt>Entropy</dt><dd class="mono num">${fmt(entropyBits(visible), 2)} of ${fmt(Math.log2(Math.max(1, visible.length)), 2)} bits</dd></div></dl>`;

    if (activeKey) {
      const again = main.querySelector<HTMLElement>(`[data-key="${CSS.escape(activeKey)}"]`);
      if (again && document.activeElement !== again) again.focus({ preventScroll: true });
    }
    layout();
    if (s.focus !== lastFocus) {
      lastFocus = s.focus;
      main.querySelectorAll<HTMLElement>('[data-arcs]').forEach(revealFocus);
    }
  }

  render();
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);
