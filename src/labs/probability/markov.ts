import {
  mulberry32,
  stationary,
  stepChain,
  setRowEntry,
  isIrreducible,
  tvDistance,
  MARKOV_PRESETS,
} from './logic';
import { Plot, ticks, linear, int, fx, need, niceCeil, reducedMotion } from './charts';

const NAMES = ['A', 'B', 'C', 'D'];
const NODE_R = 19;

type Vec = { x: number; y: number };

const norm = (v: Vec): Vec => {
  const d = Math.hypot(v.x, v.y) || 1;
  return { x: v.x / d, y: v.y / d };
};

interface Edge {
  /** Quadratic or cubic path, start, end and the point where the arrowhead aims from. */
  d: string;
  tip: Vec;
  from: Vec;
  label: Vec;
  /** Position at fraction t (0 to 1) along the path, for the moving token. */
  at: (t: number) => Vec;
}

export function initMarkov(root: HTMLElement): void {
  const nBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-mk-n]')];
  const presetBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-mk-preset]')];
  const matrixHost = need(root, '[data-mk-matrix]');
  const warn = need(root, '[data-mk-warn]');
  const live = need(root, '[data-mk-live]');
  const out = (k: string) => need(root, `[data-mk-out="${k}"]`);

  let n = 3;
  let presetId = 'mixed';
  let P: number[][] = MARKOV_PRESETS[0].build(n);
  let pi: number[] = stationary(P);
  let seed = 1;
  let rng = mulberry32(seed);
  let state = 0;
  let counts = new Array<number>(n).fill(0);
  let steps = 0;
  let lastEdge: [number, number] | null = null;
  let tokenAnim: { from: number; to: number; t: number } | null = null;
  let raf = 0;
  let nodes: Vec[] = [];

  /* ---------- state diagram ---------- */
  const edgeGeometry = (i: number, j: number, centre: Vec): Edge => {
    const p0 = nodes[i];
    const p1 = nodes[j];
    if (i === j) {
      const out0 = norm({ x: p0.x - centre.x, y: p0.y - centre.y });
      const th = Math.atan2(out0.y, out0.x);
      const pt = (ang: number, r: number): Vec => ({ x: p0.x + Math.cos(ang) * r, y: p0.y + Math.sin(ang) * r });
      const s = pt(th - 0.55, NODE_R);
      const e = pt(th + 0.55, NODE_R + 2);
      const c1 = pt(th - 0.5, NODE_R + 36);
      const c2 = pt(th + 0.5, NODE_R + 36);
      const at = (t: number): Vec => {
        const u = 1 - t;
        return {
          x: u * u * u * s.x + 3 * u * u * t * c1.x + 3 * u * t * t * c2.x + t * t * t * e.x,
          y: u * u * u * s.y + 3 * u * u * t * c1.y + 3 * u * t * t * c2.y + t * t * t * e.y,
        };
      };
      return {
        d: `M${s.x.toFixed(1)} ${s.y.toFixed(1)}C${c1.x.toFixed(1)} ${c1.y.toFixed(1)} ${c2.x.toFixed(1)} ${c2.y.toFixed(1)} ${e.x.toFixed(1)} ${e.y.toFixed(1)}`,
        tip: e,
        from: c2,
        label: pt(th, NODE_R + 30),
        at,
      };
    }
    const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const dir = norm({ x: p1.x - p0.x, y: p1.y - p0.y });
    const perp = { x: -dir.y, y: dir.x };
    const mid = { x: (p0.x + p1.x) / 2, y: (p0.y + p1.y) / 2 };
    const c = { x: mid.x + perp.x * dist * 0.24, y: mid.y + perp.y * dist * 0.24 };
    const a = norm({ x: c.x - p0.x, y: c.y - p0.y });
    const b = norm({ x: p1.x - c.x, y: p1.y - c.y });
    const s = { x: p0.x + a.x * NODE_R, y: p0.y + a.y * NODE_R };
    const e = { x: p1.x - b.x * (NODE_R + 2), y: p1.y - b.y * (NODE_R + 2) };
    const at = (t: number): Vec => {
      const u = 1 - t;
      return { x: u * u * s.x + 2 * u * t * c.x + t * t * e.x, y: u * u * s.y + 2 * u * t * c.y + t * t * e.y };
    };
    const m = at(0.42);
    return {
      d: `M${s.x.toFixed(1)} ${s.y.toFixed(1)}Q${c.x.toFixed(1)} ${c.y.toFixed(1)} ${e.x.toFixed(1)} ${e.y.toFixed(1)}`,
      tip: e,
      from: c,
      label: { x: m.x + perp.x * 9, y: m.y + perp.y * 9 },
      at,
    };
  };

  const arrowHead = (tip: Vec, from: Vec, w: number, cls: string): string => {
    const u = norm({ x: tip.x - from.x, y: tip.y - from.y });
    const len = 7 + w * 0.6;
    const hw = 3.2 + w * 0.5;
    const bx = tip.x - u.x * len;
    const by = tip.y - u.y * len;
    return `<path d="M${tip.x.toFixed(1)} ${tip.y.toFixed(1)}L${(bx - u.y * hw).toFixed(1)} ${(by + u.x * hw).toFixed(1)}L${(bx + u.y * hw).toFixed(1)} ${(by - u.x * hw).toFixed(1)}Z" class="${cls}"/>`;
  };

  const graph = new Plot(
    need(root, '[data-mk-graph]'),
    { aspect: (w) => (w < 480 ? 0.95 : 1.25), minH: 250, maxH: 400, label: 'State diagram of the Markov chain' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const centre = { x: W / 2, y: H / 2 };
      const R = Math.min(W, H) / 2 - NODE_R - 46;
      const angles = n === 3 ? [-90, 30, 150] : [-90, 0, 90, 180];
      nodes = angles.map((a) => ({ x: centre.x + R * Math.cos((a * Math.PI) / 180), y: centre.y + R * Math.sin((a * Math.PI) / 180) }));
      let g = '';
      const edges: { i: number; j: number; e: Edge; pr: number }[] = [];
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (P[i][j] >= 0.005) edges.push({ i, j, e: edgeGeometry(i, j, centre), pr: P[i][j] });
      for (const { i, j, e, pr } of edges) {
        const hot = lastEdge && lastEdge[0] === i && lastEdge[1] === j;
        const w = 0.8 + 4.2 * pr;
        g += `<path d="${e.d}" class="edge${hot ? ' hot' : ''}" style="stroke-width:${w.toFixed(2)}"/>`;
        g += arrowHead(e.tip, e.from, w, `arrow${hot ? ' hot' : ''}`);
      }
      for (const { e, pr } of edges) {
        if (pr < 0.04) continue;
        g += `<text x="${e.label.x.toFixed(1)}" y="${(e.label.y + 3.5).toFixed(1)}" text-anchor="middle" class="edge-label">${pr.toFixed(2)}</text>`;
      }
      nodes.forEach((nd, i) => {
        const here = i === state && !tokenAnim;
        g += `<circle cx="${nd.x.toFixed(1)}" cy="${nd.y.toFixed(1)}" r="${NODE_R}" class="node" style="stroke:var(--c${i + 1})"/>`;
        g += `<circle cx="${nd.x.toFixed(1)}" cy="${nd.y.toFixed(1)}" r="${NODE_R - 1.5}" style="fill:var(--c${i + 1});fill-opacity:${here ? 0.28 : 0.1}"/>`;
        g += `<text x="${nd.x.toFixed(1)}" y="${(nd.y + 5).toFixed(1)}" text-anchor="middle" class="node-label">${NAMES[i]}</text>`;
        if (here) g += `<circle cx="${nd.x.toFixed(1)}" cy="${nd.y.toFixed(1)}" r="${NODE_R + 5}" class="token-ring"/>`;
      });
      if (tokenAnim) {
        const e = edgeGeometry(tokenAnim.from, tokenAnim.to, centre);
        const q = e.at(tokenAnim.t);
        g += `<circle cx="${q.x.toFixed(1)}" cy="${q.y.toFixed(1)}" r="7" class="token"/>`;
      }
      return g;
    },
  );

  /* ---------- visit frequency bars ---------- */
  const bars = new Plot(
    need(root, '[data-mk-bars]'),
    { aspect: 1.25, minH: 250, maxH: 380, label: 'Visit frequencies' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const m = { t: 22, r: 14, b: 46, l: 54 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const freq = counts.map((c) => (steps ? c / steps : 0));
      const ymax = Math.min(1, niceCeil(Math.max(...freq, ...pi) * 1.2, 4));
      const sy = linear(0, ymax, m.t + ih, m.t);
      const slot = iw / n;
      const bw = Math.min(slot * 0.6, 72);
      let g = '';
      for (const v of ticks(0, ymax, 4)) {
        g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>`;
        g += `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" class="ax">${+v.toFixed(2)}</text>`;
      }
      g += `<text transform="translate(12 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">Share of steps</text>`;
      for (let i = 0; i < n; i++) {
        const cx = m.l + slot * (i + 0.5);
        const top = sy(freq[i]);
        g += `<rect x="${cx - bw / 2}" y="${top}" width="${bw}" height="${Math.max(0, m.t + ih - top)}" rx="2" style="fill:var(--c${i + 1});fill-opacity:.72"/>`;
        g += `<line x1="${cx - bw / 2 - 7}" x2="${cx + bw / 2 + 7}" y1="${sy(pi[i])}" y2="${sy(pi[i])}" class="pi-tick"/>`;
        if (steps) g += `<text x="${cx}" y="${Math.min(top, sy(pi[i])) - 7}" text-anchor="middle" class="val-label">${fx(freq[i], 3)}</text>`;
        g += `<text x="${cx}" y="${m.t + ih + 17}" text-anchor="middle" class="ax-strong">${NAMES[i]}</text>`;
        g += `<text x="${cx}" y="${m.t + ih + 32}" text-anchor="middle" class="ax">${int(counts[i])}</text>`;
      }
      g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" class="baseline"/>`;
      return g;
    },
  );

  /* ---------- matrix editor ---------- */
  function buildMatrix(): void {
    let h = `<table class="table mk-table"><thead><tr><th scope="col"><span class="sr-only">From state, to state</span></th>`;
    for (let j = 0; j < n; j++) h += `<th scope="col" class="r">to ${NAMES[j]}</th>`;
    h += `</tr></thead><tbody>`;
    for (let i = 0; i < n; i++) {
      h += `<tr><th scope="row">from ${NAMES[i]}</th>`;
      for (let j = 0; j < n; j++) {
        h += `<td><input type="number" inputmode="decimal" min="0" max="1" step="0.05" data-i="${i}" data-j="${j}" value="${P[i][j].toFixed(2)}" aria-label="Probability of moving from ${NAMES[i]} to ${NAMES[j]}"></td>`;
      }
      h += `</tr>`;
    }
    h += `</tbody></table>`;
    matrixHost.innerHTML = h;
  }

  function syncMatrix(): void {
    matrixHost.querySelectorAll<HTMLInputElement>('input').forEach((inp) => {
      const i = Number(inp.dataset.i);
      const j = Number(inp.dataset.j);
      if (document.activeElement !== inp) inp.value = P[i][j].toFixed(2);
    });
  }

  matrixHost.addEventListener('change', (e) => {
    const inp = e.target as HTMLInputElement;
    if (!(inp instanceof HTMLInputElement) || inp.dataset.i === undefined) return;
    const i = Number(inp.dataset.i);
    const j = Number(inp.dataset.j);
    const v = Math.round(Math.min(1, Math.max(0, Number(inp.value) || 0)) * 100) / 100;
    P[i] = setRowEntry(P[i], j, v);
    presetId = 'custom';
    markPresets();
    matrixHost.querySelectorAll<HTMLInputElement>(`input[data-i="${i}"]`).forEach((x) => (x.value = P[i][Number(x.dataset.j)].toFixed(2)));
    chainChanged(`Row ${NAMES[i]} changed. Each row still sums to 1.`);
  });

  /* ---------- readouts and updates ---------- */
  function readouts(announce = false): void {
    const freq = counts.map((c) => (steps ? c / steps : 0));
    const tv = steps ? tvDistance(freq, pi) : NaN;
    out('steps').textContent = int(steps);
    out('state').textContent = NAMES[state];
    out('tv').textContent = steps ? fx(tv, 3) : '–';
    out('pi').textContent = pi.map((v, i) => `${NAMES[i]} ${fx(v, 3)}`).join('  ·  ');
    out('seed').textContent = String(seed);
    warn.hidden = isIrreducible(P);
    graph.setLabel(`State diagram with ${n} states. The token is in state ${NAMES[state]}.`);
    bars.setLabel(`Visit frequencies after ${int(steps)} steps: ${freq.map((v, i) => `${NAMES[i]} ${fx(v, 3)}`).join(', ')}. Stationary distribution: ${pi.map((v, i) => `${NAMES[i]} ${fx(v, 3)}`).join(', ')}.`);
    if (announce) live.textContent = steps ? `${int(steps)} steps. Now in state ${NAMES[state]}. Distance to the stationary distribution ${fx(tv, 3)}.` : 'Walk reset. The token is in state A.';
  }

  function resetWalk(): void {
    cancelAnimationFrame(raf);
    raf = 0;
    tokenAnim = null;
    rng = mulberry32(seed);
    state = 0;
    counts = new Array<number>(n).fill(0);
    steps = 0;
    lastEdge = null;
  }

  function redraw(announce = false): void {
    readouts(announce);
    graph.redraw();
    bars.redraw();
  }

  function chainChanged(note: string): void {
    pi = stationary(P);
    resetWalk();
    redraw();
    live.textContent = `${note} Walk reset. Stationary distribution ${pi.map((v, i) => `${NAMES[i]} ${fx(v, 3)}`).join(', ')}.`;
  }

  /* ---------- walking ---------- */
  function finishToken(): void {
    if (!tokenAnim) return;
    cancelAnimationFrame(raf);
    raf = 0;
    tokenAnim = null;
  }

  function stepOnce(animate: boolean): void {
    const from = state;
    state = stepChain(P, state, rng);
    counts[state]++;
    steps++;
    lastEdge = [from, state];
    if (!animate) return;
    tokenAnim = { from, to: state, t: 0 };
    const t0 = performance.now();
    const tick = (now: number) => {
      if (!tokenAnim) return;
      tokenAnim.t = Math.min(1, (now - t0) / 320);
      if (tokenAnim.t >= 1) {
        tokenAnim = null;
        raf = 0;
        redraw(true);
        return;
      }
      graph.redraw();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }

  need(root, '[data-mk-step]').addEventListener('click', () => {
    finishToken();
    const animate = !reducedMotion();
    stepOnce(animate);
    if (!animate) redraw(true);
    else {
      readouts();
      bars.redraw();
    }
  });

  let running = 0;
  need(root, '[data-mk-run]').addEventListener('click', () => {
    finishToken();
    running += 1000;
    if (reducedMotion()) {
      while (running > 0) {
        stepOnce(false);
        running--;
      }
      redraw(true);
      return;
    }
    if (raf) return;
    const frame = () => {
      raf = 0;
      const k = Math.min(running, 40);
      for (let i = 0; i < k; i++) stepOnce(false);
      running -= k;
      redraw(running === 0);
      if (running > 0) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
  });

  need(root, '[data-mk-reset]').addEventListener('click', () => {
    running = 0;
    resetWalk();
    redraw(true);
  });
  need(root, '[data-mk-seed]').addEventListener('click', () => {
    running = 0;
    seed += 1;
    resetWalk();
    redraw(true);
  });

  /* ---------- structure controls ---------- */
  function markPresets(): void {
    presetBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mkPreset === presetId)));
  }
  const rebuild = (note: string) => {
    const preset = MARKOV_PRESETS.find((x) => x.id === presetId) ?? MARKOV_PRESETS[0];
    P = preset.build(n);
    buildMatrix();
    markPresets();
    running = 0;
    chainChanged(note);
  };
  nBtns.forEach((b) =>
    b.addEventListener('click', () => {
      n = Number(b.dataset.mkN);
      nBtns.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      if (presetId === 'custom') presetId = 'mixed';
      rebuild(`${n} states.`);
    }),
  );
  presetBtns.forEach((b) =>
    b.addEventListener('click', () => {
      presetId = b.dataset.mkPreset ?? 'mixed';
      rebuild(`${b.textContent?.trim()} preset.`);
    }),
  );

  buildMatrix();
  markPresets();
  syncMatrix();
  redraw();
}
