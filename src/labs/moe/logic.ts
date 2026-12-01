/* Mixture-of-experts router lab: all maths lives here. No DOM, no window.
   Tokens, router weights and noise all come from seeded generators, so the same
   seed gives the same picture. The data is illustrative: it is not from a trained model. */

export type Rng = () => number;

/** mulberry32: a small 32-bit seeded generator. Returns floats in [0, 1). */
export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** One standard normal draw (Box-Muller). */
export function randNormal(rng: Rng): number {
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const DIM = 8;
export const MAX_TOKENS = 64;
export const MAX_EXPERTS = 16;

/* ------------------------------------------------------------------ */
/* Tokens                                                              */
/* ------------------------------------------------------------------ */

export interface ClusterInfo {
  name: string;
  words: string[];
  /** Share of tokens drawn from this cluster. */
  weight: number;
}

/** Five token kinds. Tokens of one kind get similar feature vectors, so they prefer similar experts. */
export const CLUSTERS: ClusterInfo[] = [
  { name: 'function word', weight: 0.25, words: ['the', 'of', 'and', 'to', 'in', 'is', 'that', 'because', 'but', 'with', 'as', 'at', 'it', 'for', 'or', 'so'] },
  { name: 'noun', weight: 0.25, words: ['cat', 'dog', 'river', 'model', 'data', 'house', 'tree', 'sun', 'book', 'city', 'music', 'road', 'idea', 'glass', 'bird', 'wind'] },
  { name: 'code', weight: 0.2, words: ['def', 'return', 'class', 'import', 'while', 'else', 'self', 'None', 'print', 'lambda', 'try', 'yield', 'elif', 'pass', 'True', 'async'] },
  { name: 'number', weight: 0.15, words: ['7', '42', '3', '100', '0.5', '1999', '12', '8', '256', '0', '64', '2', '15', '30', '5', '9'] },
  { name: 'punctuation', weight: 0.15, words: ['.', ',', '?', '!', ';', ':', '(', ')', '"', '-', '/', '%', '*', '#', '@', '&'] },
];

export interface Token {
  label: string;
  cluster: number;
  x: number[];
}

const CLUSTER_SPREAD = 0.2;

function shuffled<T>(xs: T[], rng: Rng): T[] {
  const a = xs.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** The first n tokens of a seeded stream. A longer stream always starts with the shorter one. */
export function makeTokens(seed: number, n: number): Token[] {
  const centreRng = mulberry32((seed * 2654435761) ^ 0x51ed270b);
  const centres = CLUSTERS.map(() => Array.from({ length: DIM }, () => randNormal(centreRng)));
  const rng = mulberry32((seed * 40503) ^ 0x9e3779b1);
  const pools = CLUSTERS.map((c) => shuffled(c.words, rng));
  const used = CLUSTERS.map(() => 0);
  const tokens: Token[] = [];
  for (let t = 0; t < n; t++) {
    let u = rng();
    let c = 0;
    for (; c < CLUSTERS.length - 1; c++) {
      u -= CLUSTERS[c].weight;
      if (u < 0) break;
    }
    if (used[c] >= pools[c].length) {
      // This pool is empty: use the cluster with the most labels left.
      c = used.reduce((best, _, i) => (pools[i].length - used[i] > pools[best].length - used[best] ? i : best), 0);
    }
    const label = pools[c][used[c]++];
    const x = centres[c].map((m) => m + CLUSTER_SPREAD * randNormal(rng));
    tokens.push({ label, cluster: c, x });
  }
  return tokens;
}

/* ------------------------------------------------------------------ */
/* Router                                                              */
/* ------------------------------------------------------------------ */

export interface RouterWeights {
  /** Router weights, E rows of DIM numbers. */
  W: number[][];
  /** Noise-scale weights for noisy top-k gating, E rows of DIM numbers. */
  Wn: number[][];
}

const W_SCALE = 0.6;
const WN_SCALE = 0.3;

/** E seeded rows. Adding experts keeps the rows that were already there. */
export function makeRouter(seed: number, nExperts: number): RouterWeights {
  const r1 = mulberry32((seed * 1597334677) ^ 0x2545f491);
  const r2 = mulberry32((seed * 3266489917) ^ 0x7f4a7c15);
  const W: number[][] = [];
  const Wn: number[][] = [];
  for (let i = 0; i < nExperts; i++) {
    W.push(Array.from({ length: DIM }, () => W_SCALE * randNormal(r1)));
    Wn.push(Array.from({ length: DIM }, () => WN_SCALE * randNormal(r2)));
  }
  return { W, Wn };
}

export function cloneRouter(w: RouterWeights): RouterWeights {
  return { W: w.W.map((r) => r.slice()), Wn: w.Wn.map((r) => r.slice()) };
}

export function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export function softplus(x: number): number {
  return x > 30 ? x : Math.log1p(Math.exp(x));
}

const dot = (a: number[], b: number[]) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

/** A repeatable standard normal for the pair (a, b) under a seed. */
function hashNormal(seed: number, a: number, b: number): number {
  let h = (seed ^ 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (a + 0x7f4a7c15), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13) ^ (b + 0x165667b1), 0xc2b2ae35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  const r = mulberry32(h);
  return randNormal(r);
}

export interface Pick {
  /** Chosen expert indices, highest probability first. */
  experts: number[];
  /** Gate weights for those experts. They sum to 1. */
  gates: number[];
}

/** Choose the k largest probabilities and renormalise them to sum to 1. Ties go to the lower index. */
export function topK(probs: number[], k: number): Pick {
  const kk = Math.max(1, Math.min(k, probs.length));
  const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a] || a - b);
  const experts = order.slice(0, kk);
  const total = experts.reduce((s, i) => s + probs[i], 0);
  return { experts, gates: experts.map((i) => (total > 0 ? probs[i] / total : 1 / kk)) };
}

export interface RouteConfig {
  k: number;
  /** Noise scale for noisy top-k gating. 0 turns the noise off. */
  noise: number;
  /** Seed for the noise draws. */
  seed: number;
}

export interface Routing {
  /** Router probabilities, N rows of E numbers. They include the noise when it is on. */
  probs: number[][];
  picks: Pick[];
  /** Assignments per expert before any capacity limit. Each token counts once per chosen expert. */
  load: number[];
}

/**
 * Router: logits = W x, plus optional noise from Shazeer et al. (2017):
 * noise_i = scale * N(0,1) * softplus((Wn x)_i). Then softmax and top-k.
 */
export function route(tokens: Token[], w: RouterWeights, cfg: RouteConfig): Routing {
  const E = w.W.length;
  const probs: number[][] = [];
  const picks: Pick[] = [];
  const load = new Array<number>(E).fill(0);
  tokens.forEach((tok, t) => {
    const z = new Array<number>(E);
    for (let i = 0; i < E; i++) {
      let v = dot(w.W[i], tok.x);
      if (cfg.noise > 0) v += cfg.noise * hashNormal(cfg.seed, t, i) * softplus(dot(w.Wn[i], tok.x));
      z[i] = v;
    }
    const p = softmax(z);
    const pick = topK(p, cfg.k);
    probs.push(p);
    picks.push(pick);
    for (const e of pick.experts) load[e]++;
  });
  return { probs, picks, load };
}

/* ------------------------------------------------------------------ */
/* Capacity                                                            */
/* ------------------------------------------------------------------ */

/** capacity = ceil(cf * N * k / E): the most assignments one expert accepts. */
export function capacityFor(cf: number, n: number, k: number, e: number): number {
  return Math.max(1, Math.ceil((cf * n * k) / e - 1e-9));
}

export interface CapacityResult {
  capacity: number;
  /** kept[t][s] is false when slot s of token t overflowed its expert. */
  kept: boolean[][];
  keptLoad: number[];
  droppedLoad: number[];
  /** Assignments (token, expert pairs) that overflowed. */
  droppedAssignments: number;
  /** Tokens whose every chosen expert overflowed. */
  droppedTokens: number;
}

/**
 * Fill experts in token order. Within one token the higher-ranked expert goes first.
 * An assignment that arrives after its expert holds `capacity` assignments is dropped.
 */
export function applyCapacity(picks: Pick[], nExperts: number, capacity: number): CapacityResult {
  const keptLoad = new Array<number>(nExperts).fill(0);
  const droppedLoad = new Array<number>(nExperts).fill(0);
  let droppedAssignments = 0;
  let droppedTokens = 0;
  const kept = picks.map((p) => {
    const row = p.experts.map((e) => {
      if (keptLoad[e] < capacity) {
        keptLoad[e]++;
        return true;
      }
      droppedLoad[e]++;
      droppedAssignments++;
      return false;
    });
    if (row.length > 0 && row.every((v) => !v)) droppedTokens++;
    return row;
  });
  return { capacity, kept, keptLoad, droppedLoad, droppedAssignments, droppedTokens };
}

/* ------------------------------------------------------------------ */
/* Load-balancing loss (Switch Transformer)                            */
/* ------------------------------------------------------------------ */

/** f_i: the share of all token-to-expert assignments that go to expert i. Sums to 1. */
export function loadFractions(load: number[]): number[] {
  const total = load.reduce((a, b) => a + b, 0);
  return load.map((l) => (total > 0 ? l / total : 0));
}

/** P_i: the mean router probability of expert i over all tokens. */
export function meanProbs(probs: number[][]): number[] {
  const E = probs[0]?.length ?? 0;
  const out = new Array<number>(E).fill(0);
  for (const row of probs) for (let i = 0; i < E; i++) out[i] += row[i];
  return out.map((v) => v / Math.max(1, probs.length));
}

/** L_aux = alpha * E * sum_i f_i * P_i. With f = P = 1/E it equals alpha, its minimum. */
export function auxLoss(f: number[], P: number[], alpha: number): number {
  let s = 0;
  for (let i = 0; i < f.length; i++) s += f[i] * P[i];
  return alpha * f.length * s;
}

export interface Balance {
  f: number[];
  P: number[];
  /** E * sum f_i P_i, the loss without alpha. Its minimum is 1. */
  raw: number;
}

export function balanceOf(r: Routing): Balance {
  const f = loadFractions(r.load);
  const P = meanProbs(r.probs);
  return { f, P, raw: auxLoss(f, P, 1) };
}

/**
 * One gradient step on the router weights W. As in the Switch Transformer, f is a count, so it
 * is treated as a constant and the gradient flows through P only:
 * dL/dz[t][j] = (E / N) * p[t][j] * (f[j] - sum_i f[i] p[t][i]).
 * Because f jumps when a pick flips, a step can overshoot on small problems. A step that would
 * raise the real loss (f recomputed) by more than 10% is halved, up to 6 times. If no step passes,
 * W stays as it is. Returns the loss (without alpha) before the step.
 */
export function trainStep(tokens: Token[], w: RouterWeights, cfg: RouteConfig, lr: number): number {
  const E = w.W.length;
  const N = tokens.length;
  const r = route(tokens, w, cfg);
  const { f, raw } = balanceOf(r);
  const grad = w.W.map(() => new Array<number>(DIM).fill(0));
  for (let t = 0; t < N; t++) {
    const p = r.probs[t];
    let s = 0;
    for (let i = 0; i < E; i++) s += f[i] * p[i];
    for (let j = 0; j < E; j++) {
      const g = (E / N) * p[j] * (f[j] - s);
      const x = tokens[t].x;
      for (let d = 0; d < DIM; d++) grad[j][d] += g * x[d];
    }
  }
  let step = lr;
  for (let attempt = 0; attempt < 7; attempt++) {
    const trial = w.W.map((row, j) => row.map((v, d) => v - step * grad[j][d]));
    const after = balanceOf(route(tokens, { W: trial, Wn: w.Wn }, cfg)).raw;
    if (after <= raw * 1.1 + 1e-12) {
      w.W = trial;
      break;
    }
    step /= 2;
  }
  return raw;
}

/** The step size that the lab uses. Gradients shrink as E grows, so it scales with E. */
export function defaultLr(nExperts: number): number {
  return 0.05 * nExperts;
}

/** Run `steps` gradient steps. Changes `w`. Returns the loss before each step and after the last one. */
export function trainRouter(tokens: Token[], w: RouterWeights, cfg: RouteConfig, steps: number, lr: number): { losses: number[] } {
  const losses: number[] = [];
  for (let s = 0; s < steps; s++) losses.push(trainStep(tokens, w, cfg, lr));
  losses.push(balanceOf(route(tokens, w, cfg)).raw);
  return { losses };
}

/* ------------------------------------------------------------------ */
/* Active versus total parameters                                      */
/* ------------------------------------------------------------------ */

export interface ParamInputs {
  shared: number;
  perExpert: number;
  experts: number;
  topK: number;
}

export function moeParams(p: ParamInputs): { total: number; active: number; fraction: number } {
  const k = Math.max(0, Math.min(p.topK, p.experts));
  const total = p.shared + p.experts * p.perExpert;
  const active = p.shared + k * p.perExpert;
  return { total, active, fraction: total > 0 ? active / total : 0 };
}
