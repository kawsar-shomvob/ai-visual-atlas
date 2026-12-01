/* Probability lab: all maths lives here. No DOM, no window, no libraries.
   Every random draw comes from a seeded mulberry32 generator, so the same
   seed always gives the same experiment. */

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

export function sum(xs: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return s;
}

export function mean(xs: ArrayLike<number>): number {
  return xs.length ? sum(xs) / xs.length : NaN;
}

/** Mean and sample standard deviation (n - 1 in the denominator). */
export function meanSd(xs: ArrayLike<number>): { mean: number; sd: number } {
  const n = xs.length;
  if (n === 0) return { mean: NaN, sd: NaN };
  const mean = sum(xs) / n;
  if (n === 1) return { mean, sd: 0 };
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (xs[i] - mean) ** 2;
  return { mean, sd: Math.sqrt(ss / (n - 1)) };
}

/* ------------------------------------------------------------------ */
/* 1. Law of large numbers                                             */
/* ------------------------------------------------------------------ */

export type LlnKind = 'coin' | 'die';

export interface LlnPoint {
  n: number;
  est: number;
}

export interface LlnRun {
  kind: LlnKind;
  /** Probability of heads (coin only). */
  p: number;
  /** Face whose proportion is tracked, 1 to 6 (die only). */
  face: number;
  seed: number;
  n: number;
  /** Coin: [tails, heads]. Die: counts of faces 1 to 6. */
  counts: number[];
  /** Running proportion, dense for small n and sparse for large n. */
  history: LlnPoint[];
  rng: Rng;
}

export function createLln(kind: LlnKind, p: number, face: number, seed: number): LlnRun {
  return {
    kind,
    p,
    face,
    seed,
    n: 0,
    counts: kind === 'coin' ? [0, 0] : [0, 0, 0, 0, 0, 0],
    history: [],
    rng: mulberry32(seed),
  };
}

/** Keep every point up to n = 100, then about 90 points per decade. */
function shouldRecord(n: number): boolean {
  if (n <= 100) return true;
  const step = 10 ** (String(n).length - 2);
  return n % step === 0;
}

export function llnTracked(run: LlnRun): number {
  return run.kind === 'coin' ? run.counts[1] : run.counts[run.face - 1];
}

export function llnTruth(run: LlnRun): number {
  return run.kind === 'coin' ? run.p : 1 / 6;
}

export function llnEstimate(run: LlnRun): number {
  return run.n === 0 ? NaN : llnTracked(run) / run.n;
}

export function runTrials(run: LlnRun, trials: number): void {
  for (let i = 0; i < trials; i++) {
    if (run.kind === 'coin') run.counts[run.rng() < run.p ? 1 : 0]++;
    else run.counts[Math.floor(run.rng() * 6)]++;
    run.n++;
    if (shouldRecord(run.n)) run.history.push({ n: run.n, est: llnEstimate(run) });
  }
  const last = run.history[run.history.length - 1];
  if (run.n > 0 && (!last || last.n !== run.n)) run.history.push({ n: run.n, est: llnEstimate(run) });
}

/** Half-width of the envelope: z * sqrt(p (1 - p) / n). It shrinks like 1/sqrt(n). */
export function llnBand(n: number, truth: number, z = 2): number {
  if (n <= 0) return Infinity;
  return z * Math.sqrt((truth * (1 - truth)) / n);
}

/* ------------------------------------------------------------------ */
/* 2. Central limit theorem                                            */
/* ------------------------------------------------------------------ */

export type SourceId = 'uniform' | 'exponential' | 'bimodal' | 'bernoulli';

export interface SourceSpec {
  id: SourceId;
  /** Success probability, Bernoulli only. */
  p?: number;
}

/** Two-component normal mixture used for the bimodal source. */
export const BIMODAL = { w: [0.4, 0.6], mu: [0.2, 0.8], sd: [0.06, 0.1] } as const;

export const SOURCE_LABELS: Record<SourceId, string> = {
  uniform: 'Uniform',
  exponential: 'Exponential',
  bimodal: 'Bimodal',
  bernoulli: 'Bernoulli',
};

export function normalPdf(x: number, mu: number, sd: number): number {
  const z = (x - mu) / sd;
  return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
}

export function sourceMoments(spec: SourceSpec): { mean: number; variance: number; sd: number } {
  let mean: number;
  let variance: number;
  switch (spec.id) {
    case 'uniform':
      mean = 0.5;
      variance = 1 / 12;
      break;
    case 'exponential':
      mean = 1;
      variance = 1;
      break;
    case 'bimodal': {
      mean = 0;
      let second = 0;
      for (let i = 0; i < 2; i++) {
        mean += BIMODAL.w[i] * BIMODAL.mu[i];
        second += BIMODAL.w[i] * (BIMODAL.sd[i] ** 2 + BIMODAL.mu[i] ** 2);
      }
      variance = second - mean * mean;
      break;
    }
    case 'bernoulli': {
      const p = spec.p ?? 0.3;
      mean = p;
      variance = p * (1 - p);
      break;
    }
  }
  return { mean, variance, sd: Math.sqrt(variance) };
}

export function sampleSource(spec: SourceSpec, rng: Rng): number {
  switch (spec.id) {
    case 'uniform':
      return rng();
    case 'exponential':
      return -Math.log(1 - rng());
    case 'bimodal': {
      const c = rng() < BIMODAL.w[0] ? 0 : 1;
      return BIMODAL.mu[c] + BIMODAL.sd[c] * randNormal(rng);
    }
    case 'bernoulli':
      return rng() < (spec.p ?? 0.3) ? 1 : 0;
  }
}

/** Density of the source (probability mass at 0 and 1 for Bernoulli). */
export function sourcePdf(spec: SourceSpec, x: number): number {
  switch (spec.id) {
    case 'uniform':
      return x >= 0 && x <= 1 ? 1 : 0;
    case 'exponential':
      return x >= 0 ? Math.exp(-x) : 0;
    case 'bimodal':
      return BIMODAL.w[0] * normalPdf(x, BIMODAL.mu[0], BIMODAL.sd[0]) + BIMODAL.w[1] * normalPdf(x, BIMODAL.mu[1], BIMODAL.sd[1]);
    case 'bernoulli': {
      const p = spec.p ?? 0.3;
      return x === 1 ? p : x === 0 ? 1 - p : 0;
    }
  }
}

/** Plot range for the source panel. */
export function sourceDomain(spec: SourceSpec): [number, number] {
  switch (spec.id) {
    case 'uniform':
      return [-0.1, 1.1];
    case 'exponential':
      return [0, 5];
    case 'bimodal':
      return [-0.1, 1.1];
    case 'bernoulli':
      return [-0.5, 1.5];
  }
}

export function sampleMean(spec: SourceSpec, n: number, rng: Rng): number {
  let s = 0;
  for (let i = 0; i < n; i++) s += sampleSource(spec, rng);
  return s / n;
}

export function sampleMeans(spec: SourceSpec, n: number, count: number, rng: Rng): Float64Array {
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) out[i] = sampleMean(spec, n, rng);
  return out;
}

export interface Histogram {
  lo: number;
  hi: number;
  bins: number;
  width: number;
  counts: number[];
  /** counts / (total * width), where total is every value passed in. */
  density: number[];
}

export function histogram(values: ArrayLike<number>, lo: number, hi: number, bins: number): Histogram {
  const counts = new Array<number>(bins).fill(0);
  const width = (hi - lo) / bins;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v < lo || v > hi) continue;
    let b = Math.floor((v - lo) / width);
    if (b >= bins) b = bins - 1;
    counts[b]++;
  }
  const total = values.length;
  return { lo, hi, bins, width, counts, density: counts.map((c) => (total ? c / (total * width) : 0)) };
}

/* ------------------------------------------------------------------ */
/* 3. Bayesian updating: Beta-Binomial                                 */
/* ------------------------------------------------------------------ */

const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** Natural log of the gamma function (Lanczos approximation, about 15 digits). */
export function lnGamma(x: number): number {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lnGamma(1 - x);
  const xm = x - 1;
  let a = LANCZOS[0];
  const t = xm + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (xm + i);
  return 0.5 * Math.log(2 * Math.PI) + (xm + 0.5) * Math.log(t) - t + Math.log(a);
}

export function lnBeta(a: number, b: number): number {
  return lnGamma(a) + lnGamma(b) - lnGamma(a + b);
}

export function betaPdf(x: number, a: number, b: number): number {
  if (x < 0 || x > 1) return 0;
  if (x === 0) return a < 1 ? Infinity : a === 1 ? b : 0;
  if (x === 1) return b < 1 ? Infinity : b === 1 ? a : 0;
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - lnBeta(a, b));
}

/** Continued fraction for the incomplete beta function (modified Lentz). */
function betaContinuedFraction(x: number, a: number, b: number): number {
  const TINY = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 400; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-15) break;
  }
  return h;
}

/** Regularised incomplete beta function I_x(a, b): the Beta(a, b) cdf. */
export function betaCdf(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(a * Math.log(x) + b * Math.log(1 - x) - lnBeta(a, b));
  if (x < (a + 1) / (a + b + 2)) return (front * betaContinuedFraction(x, a, b)) / a;
  return 1 - (front * betaContinuedFraction(1 - x, b, a)) / b;
}

/** Inverse cdf by bisection. 70 halvings give full double precision. */
export function betaQuantile(q: number, a: number, b: number): number {
  if (q <= 0) return 0;
  if (q >= 1) return 1;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 70; i++) {
    const mid = (lo + hi) / 2;
    if (betaCdf(mid, a, b) < q) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/** Equal-tailed credible interval: the middle `level` of the distribution. */
export function credibleInterval(a: number, b: number, level = 0.95): [number, number] {
  const tail = (1 - level) / 2;
  return [betaQuantile(tail, a, b), betaQuantile(1 - tail, a, b)];
}

export function betaUpdate(alpha: number, beta: number, heads: number, tails: number): { alpha: number; beta: number } {
  return { alpha: alpha + heads, beta: beta + tails };
}

export function betaMean(a: number, b: number): number {
  return a / (a + b);
}

/** The binomial likelihood p^h (1-p)^t scaled to area 1. That is the Beta(h+1, t+1) density. */
export function likelihoodDensity(x: number, heads: number, tails: number): number {
  return betaPdf(x, heads + 1, tails + 1);
}

/* ------------------------------------------------------------------ */
/* 4. Least squares                                                    */
/* ------------------------------------------------------------------ */

export interface Pt {
  x: number;
  y: number;
}

export interface OlsFit {
  slope: number;
  intercept: number;
  sse: number;
  sst: number;
  r2: number;
  n: number;
}

export function sseFor(pts: Pt[], slope: number, intercept: number): number {
  let s = 0;
  for (const p of pts) {
    const r = p.y - (slope * p.x + intercept);
    s += r * r;
  }
  return s;
}

/** Ordinary least squares. Returns null when a line is undefined (fewer than 2 points or all x equal). */
export function ols(pts: Pt[]): OlsFit | null {
  const n = pts.length;
  if (n < 2) return null;
  let mx = 0;
  let my = 0;
  for (const p of pts) {
    mx += p.x;
    my += p.y;
  }
  mx /= n;
  my /= n;
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (const p of pts) {
    const dx = p.x - mx;
    const dy = p.y - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  if (sxx < 1e-12) return null;
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  const sse = sseFor(pts, slope, intercept);
  const r2 = syy < 1e-12 ? NaN : Math.max(0, 1 - sse / syy);
  return { slope, intercept, sse, sst: syy, r2, n };
}

export type PresetName = 'noisy' | 'outlier' | 'none';

const clampBox = (v: number) => Math.min(9.8, Math.max(0.2, v));
const round2 = (v: number) => Math.round(v * 100) / 100;

/** Seeded example data inside the 0 to 10 box. Illustrative, not real measurements. */
export function makePreset(name: PresetName, seed: number): Pt[] {
  const rng = mulberry32(seed * 7919 + 13);
  const pts: Pt[] = [];
  if (name === 'noisy') {
    const n = 14;
    for (let i = 0; i < n; i++) {
      const x = 0.8 + ((i + rng() * 0.8) * 8.4) / n;
      pts.push({ x: round2(x), y: round2(clampBox(1.2 + 0.7 * x + 0.9 * randNormal(rng))) });
    }
  } else if (name === 'outlier') {
    const n = 12;
    for (let i = 0; i < n; i++) {
      const x = 0.8 + ((i + rng() * 0.8) * 6.4) / n;
      pts.push({ x: round2(x), y: round2(clampBox(1 + 0.8 * x + 0.35 * randNormal(rng))) });
    }
    pts.push({ x: 9, y: 1 });
  } else {
    const n = 15;
    for (let i = 0; i < n; i++) {
      pts.push({ x: round2(0.6 + rng() * 8.8), y: round2(1 + rng() * 8) });
    }
  }
  return pts;
}

/* ------------------------------------------------------------------ */
/* 5. Markov chains                                                    */
/* ------------------------------------------------------------------ */

/** Turn a row of non-negative weights into probabilities. A row of zeros becomes uniform. */
export function normalizeRow(row: number[]): number[] {
  const clean = row.map((v) => (Number.isFinite(v) && v > 0 ? v : 0));
  const s = sum(clean);
  if (s <= 0) return clean.map(() => 1 / clean.length);
  return clean.map((v) => v / s);
}

/** Set one entry of a row. The other entries share what is left, in their current proportions. */
export function setRowEntry(row: number[], j: number, value: number): number[] {
  const v = Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0));
  const rest = 1 - v;
  const others = row.map((x, i) => (i === j ? 0 : Math.max(0, x)));
  const s = sum(others);
  return row.map((_, i) => {
    if (i === j) return v;
    if (s > 0) return (others[i] / s) * rest;
    return row.length > 1 ? rest / (row.length - 1) : 0;
  });
}

/**
 * Stationary distribution by power iteration. It iterates on the lazy chain
 * (P + I) / 2, which has the same stationary distribution but never oscillates,
 * so periodic chains such as a pure cycle converge too. It starts uniform.
 */
export function stationary(P: number[][], maxIter = 50000, tol = 1e-14): number[] {
  const n = P.length;
  let pi = new Array<number>(n).fill(1 / n);
  for (let it = 0; it < maxIter; it++) {
    const next = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      next[i] += 0.5 * pi[i];
      for (let j = 0; j < n; j++) next[j] += 0.5 * pi[i] * P[i][j];
    }
    let diff = 0;
    for (let j = 0; j < n; j++) diff += Math.abs(next[j] - pi[j]);
    pi = next;
    if (diff < tol) break;
  }
  const s = sum(pi);
  return pi.map((v) => v / s);
}

/** True when every state can reach every other state. Only then is the stationary distribution unique. */
export function isIrreducible(P: number[][]): boolean {
  const n = P.length;
  const reach = P.map((row, i) => row.map((v, j) => i === j || v > 0));
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < n; i++) {
      if (!reach[i][k]) continue;
      for (let j = 0; j < n; j++) if (reach[k][j]) reach[i][j] = true;
    }
  }
  return reach.every((row) => row.every(Boolean));
}

export function stepChain(P: number[][], state: number, rng: Rng): number {
  const row = P[state];
  const u = rng();
  let acc = 0;
  for (let j = 0; j < row.length; j++) {
    acc += row[j];
    if (u < acc) return j;
  }
  return row.length - 1;
}

/** Half the L1 distance between two distributions. 0 means equal, 1 means disjoint. */
export function tvDistance(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / 2;
}

export interface MarkovPreset {
  id: string;
  label: string;
  build: (n: number) => number[][];
}

const cycle = (n: number, forward: number) =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j === (i + 1) % n ? forward : j === i ? 1 - forward : 0)));

export const MARKOV_PRESETS: MarkovPreset[] = [
  {
    id: 'mixed',
    label: 'Mixed',
    build: (n) =>
      n === 3
        ? [
            [0.6, 0.3, 0.1],
            [0.3, 0.4, 0.3],
            [0.2, 0.3, 0.5],
          ]
        : [
            [0.5, 0.3, 0.1, 0.1],
            [0.2, 0.4, 0.3, 0.1],
            [0.1, 0.3, 0.4, 0.2],
            [0.3, 0.1, 0.2, 0.4],
          ],
  },
  {
    id: 'sticky',
    label: 'Sticky',
    build: (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 0.9 : 0.1 / (n - 1)))),
  },
  { id: 'cycle', label: 'Cycle', build: (n) => cycle(n, 0.8) },
  { id: 'uniform', label: 'Uniform', build: (n) => Array.from({ length: n }, () => new Array<number>(n).fill(1 / n)) },
];
