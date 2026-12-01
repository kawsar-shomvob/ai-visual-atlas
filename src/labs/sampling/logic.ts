// Next-token sampling: all maths. No DOM, no window.
//
// Pipeline, in the order Hugging Face `generate` applies it:
//   logits -> softmax -> divide logits by temperature -> top-k -> top-p -> min-p -> sample
// Every filter keeps some tokens, sets the rest to 0, and renormalises what is left to sum to 1.

export interface TokenLogit {
  id: number;
  token: string;
  logit: number;
}

export interface PromptData {
  text: string;
  prompt_tokens: string[];
  /** Log of the softmax denominator over the full vocabulary. */
  logsumexp: number;
  /** Share of the full-vocabulary probability held by the kept tokens. */
  top50_mass: number;
  top: TokenLogit[];
}

export interface SamplingData {
  meta: {
    model: string;
    checkpoint: string;
    vocab_size: number;
    kept: number;
    script: string;
    generated: string;
    versions: Record<string, string>;
    method: string;
  };
  prompts: PromptData[];
}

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

// ---------- distributions ----------

export const TEMP_MIN = 0.1;
export const TEMP_MAX = 2;

export function argmax(v: number[]): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

/** Softmax of logits / temperature. Stable for large logits. Temperature 0 (or less) gives a one-hot at the argmax. */
export function softmax(logits: number[], temperature = 1): number[] {
  if (logits.length === 0) return [];
  if (!(temperature > 1e-9)) {
    const out = new Array<number>(logits.length).fill(0);
    out[argmax(logits)] = 1;
    return out;
  }
  let max = -Infinity;
  for (const l of logits) if (l > max) max = l;
  const e = logits.map((l) => Math.exp((l - max) / temperature));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

/** Shannon entropy in bits. */
export function entropyBits(p: number[]): number {
  let h = 0;
  for (const v of p) if (v > 0) h -= v * Math.log2(v);
  return h;
}

/** Zero everything outside `keep` and rescale the rest to sum to 1. */
export function renormalise(p: number[], keep: boolean[]): number[] {
  let sum = 0;
  for (let i = 0; i < p.length; i++) if (keep[i]) sum += p[i];
  if (!(sum > 0)) throw new Error('renormalise: no probability left in the kept set');
  return p.map((v, i) => (keep[i] ? v / sum : 0));
}

/** Indices sorted by probability, highest first. Ties keep the lower index first. */
export function orderDesc(p: number[]): number[] {
  return p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b);
}

/** Keep exactly the k most likely tokens (all of them when k >= length). */
export function topKKeep(p: number[], k: number): boolean[] {
  const keep = new Array<boolean>(p.length).fill(false);
  const n = Math.max(1, Math.min(p.length, Math.floor(k)));
  for (const i of orderDesc(p).slice(0, n)) keep[i] = true;
  return keep;
}

/** Keep the smallest set of top tokens whose probabilities add up to at least `top`. */
export function topPKeep(p: number[], top: number): boolean[] {
  const keep = new Array<boolean>(p.length).fill(false);
  let cum = 0;
  for (const i of orderDesc(p)) {
    keep[i] = true;
    cum += p[i];
    if (cum >= top - 1e-12) break;
  }
  return keep;
}

/** Keep tokens whose probability is at least `minP` times the largest probability. */
export function minPKeep(p: number[], minP: number): boolean[] {
  let max = 0;
  for (const v of p) if (v > max) max = v;
  const cut = minP * max;
  return p.map((v) => v >= cut && v > 0);
}

export interface Settings {
  temperature: number;
  /** null = off */
  topK: number | null;
  topP: number | null;
  minP: number | null;
}

export type StageId = 'softmax' | 'temperature' | 'topk' | 'topp' | 'minp';

export interface Stage {
  id: StageId;
  /** False when the control is off: the stage passes its input through unchanged. */
  active: boolean;
  probs: number[];
  keep: boolean[];
  kept: number;
  entropy: number;
}

export interface PipelineResult {
  stages: Stage[];
  /** The distribution that is sampled from. */
  final: number[];
}

function stage(id: StageId, active: boolean, probs: number[], keep?: boolean[]): Stage {
  const k = keep ?? probs.map((v) => v > 0);
  return { id, active, probs, keep: k, kept: k.filter(Boolean).length, entropy: entropyBits(probs) };
}

/**
 * Run the whole pipeline on a list of logits.
 * Stages: softmax (T = 1), temperature, top-k, top-p, min-p. A filter that is off keeps everything its input kept.
 */
export function runPipeline(logits: number[], s: Settings): PipelineResult {
  const base = softmax(logits, 1);
  const temp = softmax(logits, s.temperature);
  const stages: Stage[] = [stage('softmax', true, base), stage('temperature', true, temp)];

  let cur = temp;
  const filters: [StageId, number | null, (p: number[], v: number) => boolean[]][] = [
    ['topk', s.topK, topKKeep],
    ['topp', s.topP, topPKeep],
    ['minp', s.minP, minPKeep],
  ];
  for (const [id, value, keepFn] of filters) {
    if (value === null) {
      stages.push(stage(id, false, cur, cur.map((v) => v > 0)));
      continue;
    }
    const keep = keepFn(cur, value);
    cur = renormalise(cur, keep);
    stages.push(stage(id, true, cur, keep));
  }
  return { stages, final: cur };
}

// ---------- sampling ----------

/** Draw one index from p by inverting the cumulative sum at u in [0, 1). */
export function sampleIndex(p: number[], u: number): number {
  let cum = 0;
  let last = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] <= 0) continue;
    cum += p[i];
    last = i;
    if (u < cum) return i;
  }
  return last;
}

export interface SampleRun {
  /** Drawn indices, in order. */
  draws: number[];
  /** Count per index. */
  counts: number[];
}

export function sampleMany(p: number[], n: number, rng: () => number): SampleRun {
  const draws: number[] = [];
  const counts = new Array<number>(p.length).fill(0);
  for (let k = 0; k < n; k++) {
    const i = sampleIndex(p, rng());
    draws.push(i);
    counts[i]++;
  }
  return { draws, counts };
}

// ---------- data helpers ----------

/**
 * Probabilities of the kept tokens in the full vocabulary: exp(logit - logsumexp).
 * The chart works on the kept tokens only, so this is what the page quotes for "share of all probability".
 */
export function fullVocabProbs(prompt: PromptData): number[] {
  return prompt.top.map((t) => Math.exp(t.logit - prompt.logsumexp));
}

export interface TokenView {
  /** True when the token starts with a space. */
  space: boolean;
  /** Token text without that leading space, with control characters written out. */
  text: string;
}

/** Make a token readable: show a leading space as its own mark and write newlines and tabs as escapes. */
export function viewToken(t: string): TokenView {
  const space = t.startsWith(' ');
  const rest = space ? t.slice(1) : t;
  const text = rest.replace(/\n/g, '\\n').replace(/\t/g, '\\t').replace(/\r/g, '\\r');
  return { space, text: text === '' && space ? '' : text };
}

export const plainToken = (t: string): string => {
  const v = viewToken(t);
  return (v.space ? ' ' : '') + v.text;
};

/** Format a probability with 3 decimals. */
export const fmtP = (p: number): string => p.toFixed(3);

/** Bits as a short string. */
export const fmtBits = (h: number): string => h.toFixed(2);
