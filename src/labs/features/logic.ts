/** Feature lookup logic. Pure functions that turn a Neuronpedia feature response into a view model. */

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Json = Record<string, any>;

export const MODEL = 'gpt2-small';
export const LAYERS = 12;
export const FEATURES_PER_LAYER = 24576;

export interface Example { tokens: string[]; values: number[]; maxIdx: number; max: number }
export interface FeatureView {
  layer: number;
  index: number;
  descriptions: string[];
  maxAct: number;
  /** Fraction of tokens on which the feature is non-zero (0 to 1). */
  frac: number;
  promotes: string[];
  suppresses: string[];
  examples: Example[];
}

export const sourceId = (layer: number) => `${layer}-res-jb`;
export const apiUrl = (layer: number, index: number) => `https://www.neuronpedia.org/api/feature/${MODEL}/${sourceId(layer)}/${index}`;
export const pageUrl = (layer: number, index: number) => `https://www.neuronpedia.org/${MODEL}/${sourceId(layer)}/${index}`;

export function validate(layer: number, index: number): string | null {
  if (!Number.isInteger(layer) || layer < 0 || layer >= LAYERS) return `Layer must be a whole number from 0 to ${LAYERS - 1}.`;
  if (!Number.isInteger(index) || index < 0 || index >= FEATURES_PER_LAYER) return `Feature must be a whole number from 0 to ${FEATURES_PER_LAYER - 1}.`;
  return null;
}

export function parseFeature(j: Json): FeatureView {
  const acts: Json[] = Array.isArray(j.activations) ? j.activations : [];
  const examples = acts
    .filter((a) => Array.isArray(a.tokens) && Array.isArray(a.values) && typeof a.maxValue === 'number')
    .map((a) => ({ tokens: a.tokens.map(String), values: a.values.map(Number), maxIdx: Number(a.maxValueTokenIndex ?? 0), max: a.maxValue as number }))
    .sort((a, b) => b.max - a.max);
  return {
    layer: Number(j.layer?.toString().split('-')[0] ?? 0),
    index: Number(j.index ?? 0),
    descriptions: (Array.isArray(j.explanations) ? j.explanations : []).map((e: Json) => String(e.description ?? '')).filter(Boolean),
    maxAct: Number(j.maxActApprox ?? examples[0]?.max ?? 0),
    frac: Number(j.frac_nonzero ?? 0),
    promotes: (Array.isArray(j.pos_str) ? j.pos_str : []).slice(0, 12).map(String),
    suppresses: (Array.isArray(j.neg_str) ? j.neg_str : []).slice(0, 12).map(String),
    examples,
  };
}

/** A window of tokens around the strongest token, so long texts stay readable. */
export function window(ex: Example, before = 14, after = 5): { tokens: string[]; values: number[]; maxIdx: number } {
  const start = Math.max(0, ex.maxIdx - before);
  const end = Math.min(ex.tokens.length, ex.maxIdx + after + 1);
  return { tokens: ex.tokens.slice(start, end), values: ex.values.slice(start, end), maxIdx: ex.maxIdx - start };
}

/** 0 to 1 shade for a token, relative to the strongest activation in the examples. Negative or tiny values give 0. */
export const intensity = (value: number, max: number) => (max > 0 && value > 0 ? Math.min(1, value / max) : 0);

/** Show whitespace in a token so it can be seen. */
export const visible = (t: string) => t.replace(/\n/g, '↵').replace(/\t/g, '→');

export const fmtPercent = (frac: number) => {
  const p = frac * 100;
  return p >= 1 ? `${p.toFixed(1)}%` : p >= 0.1 ? `${p.toFixed(2)}%` : `${p.toFixed(3)}%`;
};

export const PRESETS: { label: string; layer: number; index: number }[] = [
  { label: 'Electricity', layer: 6, index: 1234 },
  { label: 'The word “rogue”', layer: 4, index: 1228 },
  { label: 'Tongue', layer: 2, index: 7315 },
  { label: 'Military ranks', layer: 8, index: 1624 },
  { label: 'Slowing down', layer: 2, index: 16627 },
  { label: 'Historical figures', layer: 10, index: 13910 },
];
