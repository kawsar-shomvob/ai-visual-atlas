// Attention, step by step: all maths. No DOM, no window.
//
// Shapes (T = number of tokens, d = D_MODEL):
//   X  T x d       token embeddings
//   Wq d x dk      Wk d x dk      Wv d x dk   (d_v = d_k)
//   Q  T x dk      K  T x dk      V  T x dk
//   S  T x T       scores = Q K^T (/ sqrt(dk) when `scale` is on)
//   A  T x T       softmax(S) per row, with an optional causal mask
//   Z  T x dk      A V
// Weights and embeddings are random and untrained. They show the mechanics, not meaning.

export type Matrix = number[][];

export const D_MODEL = 8;
export const MAX_TOKENS = 12;
export const DK_MIN = 2;
export const DK_MAX = 64;
export const DEFAULT_SENTENCE = 'The animal did not cross the street because it was too tired';

// ---------- seeded randomness ----------

/** Small fast PRNG. Same seed, same stream. Returns floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a hash of the parts, as an unsigned 32-bit integer. */
export function hash32(...parts: (string | number)[]): number {
  let h = 0x811c9dc5;
  const s = parts.join('\u0001');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/** One standard-normal draw (Box-Muller). */
export function gaussian(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ---------- tokens and embeddings ----------

export interface TokenizeResult {
  tokens: string[];
  /** True when the text had more than `max` tokens and the rest was dropped. */
  truncated: boolean;
  /** Token count before truncation. */
  total: number;
}

/** Words (letters, digits, inner apostrophes) and single punctuation marks. */
export function tokenize(text: string, max = MAX_TOKENS): TokenizeResult {
  const all = text.match(/[\p{L}\p{N}]+(?:['\u2019][\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]/gu) ?? [];
  return { tokens: all.slice(0, max), truncated: all.length > max, total: all.length };
}

/** Embedding of one word: a fixed pseudo-random vector derived from a hash of the word and the seed. */
export function embedWord(word: string, seed: number, dModel = D_MODEL): number[] {
  const rng = mulberry32(hash32('emb', seed, word));
  return Array.from({ length: dModel }, () => gaussian(rng));
}

/** X: one row per token. The same word always gets the same row. */
export function embed(tokens: string[], seed: number, dModel = D_MODEL): Matrix {
  return tokens.map((t) => embedWord(t, seed, dModel));
}

export type WeightKind = 'q' | 'k' | 'v';

/**
 * A d_model x cols projection matrix, entries ~ N(0, 1/d_model).
 * Each column has its own stream, so growing `cols` keeps the existing columns.
 */
export function weightMatrix(kind: WeightKind, head: number, seed: number, cols: number, dModel = D_MODEL): Matrix {
  const W: Matrix = Array.from({ length: dModel }, () => new Array<number>(cols).fill(0));
  const s = 1 / Math.sqrt(dModel);
  for (let j = 0; j < cols; j++) {
    const rng = mulberry32(hash32('w', seed, kind, head, j));
    for (let i = 0; i < dModel; i++) W[i][j] = gaussian(rng) * s;
  }
  return W;
}

// ---------- matrix helpers ----------

export function shape(M: Matrix): [number, number] {
  return [M.length, M.length ? M[0].length : 0];
}

export function transpose(M: Matrix): Matrix {
  const [r, c] = shape(M);
  const out: Matrix = Array.from({ length: c }, () => new Array<number>(r).fill(0));
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out[j][i] = M[i][j];
  return out;
}

export function matmul(A: Matrix, B: Matrix): Matrix {
  const [n, m] = shape(A);
  const [m2, p] = shape(B);
  if (m !== m2) throw new Error(`matmul shape mismatch: ${n}x${m} times ${m2}x${p}`);
  const out: Matrix = Array.from({ length: n }, () => new Array<number>(p).fill(0));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < m; k++) {
      const a = A[i][k];
      for (let j = 0; j < p; j++) out[i][j] += a * B[k][j];
    }
  }
  return out;
}

/** Row-wise softmax. Entries equal to -Infinity get exactly 0. Every row needs at least one finite entry. */
export function softmaxRows(M: Matrix): Matrix {
  return M.map((row) => {
    let max = -Infinity;
    for (const v of row) if (v > max) max = v;
    const e = row.map((v) => (v === -Infinity ? 0 : Math.exp(v - max)));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  });
}

/** Key j is hidden from query i when j > i. */
export const isMasked = (i: number, j: number, causal: boolean): boolean => causal && j > i;

export function applyCausalMask(S: Matrix): Matrix {
  return S.map((row, i) => row.map((v, j) => (j > i ? -Infinity : v)));
}

// ---------- one head, many heads ----------

export interface HeadOptions {
  dk: number;
  /** Divide the scores by sqrt(d_k). */
  scale: boolean;
  causal: boolean;
  seed: number;
  head: number;
}

export interface HeadResult {
  Wq: Matrix;
  Wk: Matrix;
  Wv: Matrix;
  Q: Matrix;
  K: Matrix;
  V: Matrix;
  /** Q K^T before any scaling. */
  raw: Matrix;
  /** Scores shown in step 3: raw, divided by sqrt(d_k) when scaling is on. */
  scores: Matrix;
  /** Scores after the mask: -Infinity where a key is hidden. */
  masked: Matrix;
  /** A = softmax(masked), row by row. */
  weights: Matrix;
  /** Z = A V. */
  out: Matrix;
}

export function attentionHead(X: Matrix, o: HeadOptions): HeadResult {
  const Wq = weightMatrix('q', o.head, o.seed, o.dk);
  const Wk = weightMatrix('k', o.head, o.seed, o.dk);
  const Wv = weightMatrix('v', o.head, o.seed, o.dk);
  const Q = matmul(X, Wq);
  const K = matmul(X, Wk);
  const V = matmul(X, Wv);
  const raw = matmul(Q, transpose(K));
  const f = o.scale ? 1 / Math.sqrt(o.dk) : 1;
  const scores = raw.map((r) => r.map((v) => v * f));
  const masked = o.causal ? applyCausalMask(scores) : scores;
  const weights = softmaxRows(masked);
  const out = matmul(weights, V);
  return { Wq, Wk, Wv, Q, K, V, raw, scores, masked, weights, out };
}

export interface MultiHeadResult {
  heads: HeadResult[];
  /** Heads' outputs side by side: T x (heads * d_v). */
  concat: Matrix;
}

export function multiHead(X: Matrix, heads: number, o: Omit<HeadOptions, 'head'>): MultiHeadResult {
  const hs = Array.from({ length: heads }, (_, h) => attentionHead(X, { ...o, head: h }));
  const concat = X.map((_, i) => hs.flatMap((r) => r.out[i]));
  return { heads: hs, concat };
}

// ---------- statistics ----------

export const rowSums = (A: Matrix): number[] => A.map((r) => r.reduce((a, b) => a + b, 0));

export const maxWeight = (row: number[]): number => row.reduce((a, b) => Math.max(a, b), 0);

/** Shannon entropy of a probability row, in bits. 0 log 0 counts as 0. */
export function entropyBits(row: number[]): number {
  let h = 0;
  for (const p of row) if (p > 0) h -= p * Math.log2(p);
  return h;
}

export const meanMaxWeight = (A: Matrix): number => A.reduce((a, r) => a + maxWeight(r), 0) / Math.max(1, A.length);
export const meanEntropyBits = (A: Matrix): number => A.reduce((a, r) => a + entropyBits(r), 0) / Math.max(1, A.length);

/** Number of keys query i can see. */
export const visibleKeys = (i: number, T: number, causal: boolean): number => (causal ? i + 1 : T);

export const maxAbs = (M: Matrix): number => {
  let m = 0;
  for (const r of M) for (const v of r) if (Number.isFinite(v) && Math.abs(v) > m) m = Math.abs(v);
  return m;
};

export interface SaturationPoint {
  dk: number;
  scaled: number;
  unscaled: number;
}

/**
 * Mean max attention weight (over rows) for head 0 as d_k grows, with and without the 1/sqrt(d_k) factor.
 * Same sentence, same seed, same X. Weight columns are nested, so the raw scores for d_k are a running sum
 * over the first d_k columns of Q and K: one pass covers every d_k.
 */
export function saturationCurve(
  X: Matrix,
  o: { seed: number; causal: boolean },
  dks: number[] = Array.from({ length: DK_MAX - DK_MIN + 1 }, (_, i) => DK_MIN + i),
): SaturationPoint[] {
  const T = X.length;
  const maxDk = dks.reduce((a, b) => Math.max(a, b), 1);
  const Q = matmul(X, weightMatrix('q', 0, o.seed, maxDk));
  const K = matmul(X, weightMatrix('k', 0, o.seed, maxDk));
  const raw: Matrix = Array.from({ length: T }, () => new Array<number>(T).fill(0));
  const want = new Set(dks);
  const byDk = new Map<number, SaturationPoint>();
  for (let c = 0; c < maxDk; c++) {
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) raw[i][j] += Q[i][c] * K[j][c];
    const dk = c + 1;
    if (!want.has(dk)) continue;
    const f = 1 / Math.sqrt(dk);
    const unscaledScores = o.causal ? applyCausalMask(raw) : raw;
    const scaledScores = unscaledScores.map((r) => r.map((v) => v * f));
    byDk.set(dk, { dk, scaled: meanMaxWeight(softmaxRows(scaledScores)), unscaled: meanMaxWeight(softmaxRows(unscaledScores)) });
  }
  return dks.map((dk) => byDk.get(dk) as SaturationPoint);
}

// ---------- real GPT-2 maps ----------

/** Decode one head from the data file: the causal lower triangle in thousandths, row by row, into an n x n matrix. */
export function decodeCausalHead(flat: number[], n: number): Matrix {
  if (flat.length !== (n * (n + 1)) / 2) throw new Error(`expected ${(n * (n + 1)) / 2} values, got ${flat.length}`);
  const M: Matrix = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  let k = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) M[i][j] = flat[k++] / 1000;
  return M;
}

// ---------- formatting ----------

/** Fixed decimals with a true minus sign, and no "-0.00". */
export function fmt(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return '\u2013';
  const s = Math.abs(v).toFixed(digits);
  const neg = v < 0 && Number(s) !== 0;
  return (neg ? '\u2212' : '') + s;
}
