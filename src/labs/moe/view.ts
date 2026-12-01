import { CLUSTERS, type Token, type Routing, type CapacityResult, type Balance } from './logic';
import { ticks, niceCeil, linear, pathOf, fx, int, clamp, esc } from './charts';

export interface RouterView {
  tokens: Token[];
  E: number;
  k: number;
  routing: Routing;
  cap: CapacityResult;
  bal: Balance;
}

export interface Geo {
  W: number;
  H: number;
  /** Width of the token label column. */
  LW: number;
  /** Width of one expert column. */
  CW: number;
  /** Height of one token row. */
  RH: number;
  barTop: number;
  /** y of the bar baseline. */
  base: number;
  headY: number;
  matTop: number;
  compact: boolean;
}

/** Layout of the figure: load bars on top, expert header, then one row per token. */
export function geometry(hostW: number, N: number, E: number): Geo {
  const compact = hostW < 520;
  const LW = compact ? 66 : 84;
  const CW = clamp((hostW - LW - 10) / E, 30, 72);
  const W = Math.max(hostW, Math.ceil(LW + CW * E + 10));
  const RH = N <= 24 ? 28 : N <= 40 ? 22 : 17;
  const barTop = 46;
  const base = barTop + 112;
  const headY = base + 18;
  const matTop = base + 28;
  return { W, H: matTop + N * RH + 8, LW, CW, RH, barTop, base, headY, matTop, compact };
}

/** Number of fill levels. Cells with the same level share one SVG path, which keeps the DOM small. */
const LEVELS = 16;

/** Fill strength for a level. Capped so the printed gate weight stays readable. */
const levelOpacity = (level: number): number => 0.04 + 0.56 * (level / (LEVELS - 1));

const trim = (v: number): string => (Number.isInteger(v) ? String(v) : v.toFixed(1));

export function drawRouter(v: RouterView, g: Geo): string {
  const { tokens, E, k, routing, cap, bal } = v;
  const N = tokens.length;
  const balanced = (N * k) / E;
  const pMarks = bal.P.map((p) => p * N * k);
  const ymax = niceCeil(Math.max(...routing.load, ...pMarks, cap.capacity, balanced, 3) * 1.12, 4);
  const sy = linear(0, ymax, g.base, g.barTop);
  const left = g.LW;
  const right = g.LW + g.CW * E;
  let s = '';

  /* ----- load bars ----- */
  s += `<text x="4" y="14" class="axt">Tokens routed to each expert</text>`;
  for (const t of ticks(0, ymax, 4)) {
    s += `<line x1="${left}" x2="${right}" y1="${sy(t)}" y2="${sy(t)}" class="grid"/>`;
    s += `<text x="${left - 8}" y="${sy(t) + 4}" text-anchor="end" class="ax">${t}</text>`;
  }
  for (let e = 0; e < E; e++) {
    const cx = left + g.CW * (e + 0.5);
    const bw = g.CW * 0.62;
    const keptH = sy(0) - sy(cap.keptLoad[e]);
    const dropH = sy(0) - sy(cap.droppedLoad[e]);
    if (keptH > 0) s += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${(g.base - keptH).toFixed(1)}" width="${bw.toFixed(1)}" height="${keptH.toFixed(1)}" class="bar-kept"/>`;
    if (dropH > 0) s += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${(g.base - keptH - dropH).toFixed(1)}" width="${bw.toFixed(1)}" height="${dropH.toFixed(1)}" class="bar-drop"/>`;
    s += `<text x="${cx.toFixed(1)}" y="${(g.base - keptH - dropH - 5).toFixed(1)}" text-anchor="middle" class="val-label">${routing.load[e]}</text>`;
  }
  s += `<line x1="${left}" x2="${right}" y1="${g.base}" y2="${g.base}" class="baseline"/>`;
  const yb = sy(balanced);
  const yc = sy(cap.capacity);
  s += `<line x1="${left}" x2="${right}" y1="${yb.toFixed(1)}" y2="${yb.toFixed(1)}" class="balanced-line"/>`;
  s += `<line x1="${left}" x2="${right}" y1="${yc.toFixed(1)}" y2="${yc.toFixed(1)}" class="capacity-line"/>`;
  // legend row: the numbers for the two reference lines and the probability marker
  const capTxt = `capacity ${cap.capacity}`;
  const balTxt = `balanced ${trim(balanced)}`;
  let lx = 4;
  s += `<line x1="${lx}" x2="${lx + 16}" y1="31" y2="31" class="capacity-line"/><text x="${lx + 22}" y="35" class="ax">${capTxt}</text>`;
  lx += 22 + capTxt.length * 6.6 + 14;
  s += `<line x1="${lx}" x2="${lx + 16}" y1="31" y2="31" class="balanced-line"/><text x="${lx + 22}" y="35" class="ax">${balTxt}</text>`;
  lx += 22 + balTxt.length * 6.6 + 14;
  if (!g.compact) s += `<circle cx="${lx + 5}" cy="31" r="3.6" class="p-mark"/><text x="${lx + 15}" y="35" class="ax">mean probability × N·k</text>`;
  // mean router probability, drawn on the same scale as a count: P_i * N * k
  for (let e = 0; e < E; e++) {
    const cx = left + g.CW * (e + 0.5) + g.CW * 0.31 + 4;
    s += `<circle cx="${cx.toFixed(1)}" cy="${sy(bal.P[e] * N * k).toFixed(1)}" r="3.6" class="p-mark"/>`;
  }

  /* ----- expert header ----- */
  for (let e = 0; e < E; e++) {
    const cx = left + g.CW * (e + 0.5);
    s += `<text x="${cx.toFixed(1)}" y="${g.headY}" text-anchor="middle" class="ax-strong">${g.CW < 40 ? e + 1 : `E${e + 1}`}</text>`;
  }

  /* ----- assignment matrix ----- */
  // Shaded cells: one path per fill level, not one element per cell.
  const paths: string[] = new Array<string>(LEVELS).fill('');
  const cw = g.CW - 2;
  const ch = g.RH - 2;
  const outlines: string[] = [];
  const gates: string[] = [];
  const labels: string[] = [];
  const fontCls = g.compact ? 'tok tok-sm' : 'tok';
  for (let t = 0; t < N; t++) {
    const y = g.matTop + t * g.RH + 1;
    const pick = routing.picks[t];
    const keptRow = cap.kept[t];
    const dead = keptRow.every((x) => !x);
    const mid = g.matTop + t * g.RH + g.RH / 2;
    labels.push(
      dead
        ? `<text x="9" y="${(mid + 4.5).toFixed(1)}" text-anchor="middle" class="dead-x">×</text>`
        : `<circle cx="9" cy="${mid.toFixed(1)}" r="3.5" style="fill:var(--c${tokens[t].cluster + 1})"/>`,
      `<text x="19" y="${(mid + 4).toFixed(1)}" class="${fontCls}${dead ? ' dead' : ''}">${esc(tokens[t].label)}</text>`,
    );
    for (let e = 0; e < E; e++) {
      const slot = pick.experts.indexOf(e);
      const lost = slot >= 0 && !keptRow[slot];
      const x = (left + g.CW * e + 1).toFixed(1);
      if (!lost) {
        const level = Math.min(LEVELS - 1, Math.round(Math.sqrt(Math.max(0, routing.probs[t][e])) * (LEVELS - 1)));
        paths[level] += `M${x} ${y}h${cw.toFixed(1)}v${ch}h${(-cw).toFixed(1)}z`;
      }
      if (slot >= 0) {
        outlines.push(`<rect x="${x}" y="${y}" width="${cw.toFixed(1)}" height="${ch}" class="${lost ? 'lost' : 'picked'}"/>`);
        gates.push(
          `<text x="${(left + g.CW * (e + 0.5)).toFixed(1)}" y="${(mid + 3.6).toFixed(1)}" text-anchor="middle" class="gate${lost ? ' lost' : ''}">${pick.gates[slot].toFixed(2)}</text>`,
        );
      }
    }
  }
  paths.forEach((d, level) => {
    if (d) s += `<path d="${d}" class="cellfill" fill-opacity="${levelOpacity(level).toFixed(3)}"/>`;
  });
  s += outlines.join('') + labels.join('') + gates.join('');
  return s;
}

/** Which token row and expert column a point inside the SVG falls on, or null. */
export function cellAt(g: Geo, N: number, E: number, x: number, y: number): { t: number; e: number } | null {
  const e = Math.floor((x - g.LW) / g.CW);
  const t = Math.floor((y - g.matTop) / g.RH);
  return e >= 0 && e < E && t >= 0 && t < N ? { t, e } : null;
}

/** An outline for the cell under the pointer. */
export function hoverRect(g: Geo, t: number, e: number): string {
  const x = g.LW + g.CW * e + 1;
  const y = g.matTop + t * g.RH + 1;
  return `<rect class="hover" x="${x.toFixed(1)}" y="${y}" width="${(g.CW - 2).toFixed(1)}" height="${g.RH - 2}" pointer-events="none"/>`;
}

/** Text for the cell inspector. */
export function describeCell(v: RouterView, t: number, e: number): string {
  const tok = v.tokens[t];
  const slot = v.routing.picks[t].experts.indexOf(e);
  const p = v.routing.probs[t][e];
  const base = `“${tok.label}” (${CLUSTERS[tok.cluster].name}) to expert ${e + 1}: router probability ${fx(p, 3)}`;
  if (slot < 0) return `${base}. Not in the top ${v.k}.`;
  const gate = v.routing.picks[t].gates[slot];
  return `${base}. Top-${v.k} pick number ${slot + 1}, gate weight ${fx(gate, 3)}. ${v.cap.kept[t][slot] ? 'Kept.' : 'Dropped: the expert was full.'}`;
}

/** Loss curve: the auxiliary loss after each training step, with the minimum alpha as a dashed line. */
export function drawLoss(history: number[], alpha: number, W: number, H: number): string {
  const m = { t: 14, r: 14, b: 40, l: 64 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const vals = history.map((h) => h * alpha);
  const lo0 = Math.min(alpha, ...vals);
  const hi0 = Math.max(alpha, ...vals);
  const pad = Math.max((hi0 - lo0) * 0.12, alpha * 0.02);
  const lo = lo0 - pad;
  const hi = hi0 + pad;
  const xmax = Math.max(history.length - 1, 10);
  const sx = linear(0, xmax, m.l, m.l + iw);
  const sy = linear(lo, hi, m.t + ih, m.t);
  const tk = ticks(lo, hi, 4);
  const step = tk.length > 1 ? tk[1] - tk[0] : alpha;
  const dec = clamp(Math.ceil(-Math.log10(step)) + 0, 0, 6);
  let s = '';
  for (const t of tk) {
    s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(t)}" y2="${sy(t)}" class="grid"/>`;
    s += `<text x="${m.l - 8}" y="${sy(t) + 4}" text-anchor="end" class="ax">${t.toFixed(dec)}</text>`;
  }
  for (const t of ticks(0, xmax, 5)) {
    s += `<line x1="${sx(t)}" x2="${sx(t)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="tick"/>`;
    s += `<text x="${sx(t)}" y="${m.t + ih + 17}" text-anchor="middle" class="ax">${int(t)}</text>`;
  }
  s += `<text x="${m.l + iw / 2}" y="${H - 5}" text-anchor="middle" class="axt">Training step</text>`;
  s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" class="baseline"/>`;
  s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(alpha).toFixed(1)}" y2="${sy(alpha).toFixed(1)}" class="balanced-line"/>`;
  s += `<text x="${m.l + 6}" y="${(sy(alpha) - 6).toFixed(1)}" text-anchor="start" class="ax halo">minimum, α = ${alpha}</text>`;
  if (history.length >= 2) {
    const pts = history.map((h, i) => [sx(i), sy(h * alpha)] as [number, number]);
    s += `<path d="${pathOf(pts)}" class="series"/>`;
    const last = pts[pts.length - 1];
    s += `<circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="4.5" class="now"/>`;
  } else {
    if (history.length === 1) s += `<circle cx="${sx(0)}" cy="${sy(history[0] * alpha).toFixed(1)}" r="4.5" class="now"/>`;
    s += `<text x="${m.l + iw / 2}" y="${m.t + ih / 2}" text-anchor="middle" class="hint">Train the router to draw the curve</text>`;
  }
  return s;
}
