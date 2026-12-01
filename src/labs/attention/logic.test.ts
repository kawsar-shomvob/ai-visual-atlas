import { describe, expect, it } from 'vitest';
import gpt2Raw from '../../../public/data/attention/gpt2-heads.json?raw';
import {
  D_MODEL,
  DEFAULT_SENTENCE,
  MAX_TOKENS,
  applyCausalMask,
  attentionHead,
  decodeCausalHead,
  embed,
  embedWord,
  entropyBits,
  fmt,
  mulberry32,
  matmul,
  meanMaxWeight,
  multiHead,
  rowSums,
  saturationCurve,
  shape,
  softmaxRows,
  tokenize,
  transpose,
  weightMatrix,
} from './logic';

const sentence = tokenize(DEFAULT_SENTENCE).tokens;
const X = embed(sentence, 1);
const base = { dk: 8, scale: true, causal: false, seed: 1, head: 0 };

describe('tokenize', () => {
  it('splits words and punctuation', () => {
    expect(tokenize('Hello, world!').tokens).toEqual(['Hello', ',', 'world', '!']);
    expect(tokenize("don't stop").tokens).toEqual(["don't", 'stop']);
  });
  it('keeps the default sentence at 12 tokens', () => {
    expect(sentence).toHaveLength(12);
    expect(tokenize(DEFAULT_SENTENCE).truncated).toBe(false);
  });
  it('truncates at the maximum and says so', () => {
    const r = tokenize('a b c d e f g h i j k l m n');
    expect(r.tokens).toHaveLength(MAX_TOKENS);
    expect(r.truncated).toBe(true);
    expect(r.total).toBe(14);
  });
  it('returns nothing for blank text', () => {
    expect(tokenize('   ').tokens).toEqual([]);
  });
});

describe('seeded randomness', () => {
  it('repeats for the same seed', () => {
    const a = mulberry32(7);
    const b = mulberry32(7);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });
  it('gives a word the same embedding every time, and different words different ones', () => {
    expect(embedWord('animal', 3)).toEqual(embedWord('animal', 3));
    expect(embedWord('animal', 3)).not.toEqual(embedWord('street', 3));
    expect(embedWord('animal', 3)).not.toEqual(embedWord('animal', 4));
  });
  it('keeps existing weight columns when d_k grows', () => {
    const small = weightMatrix('q', 0, 5, 4);
    const big = weightMatrix('q', 0, 5, 9);
    expect(big.map((r) => r.slice(0, 4))).toEqual(small);
  });
  it('gives each head its own weights', () => {
    expect(weightMatrix('k', 0, 5, 4)).not.toEqual(weightMatrix('k', 1, 5, 4));
  });
});

describe('shapes', () => {
  it('X is T x d_model', () => {
    expect(shape(X)).toEqual([12, D_MODEL]);
  });
  it('every matrix has the expected shape', () => {
    const dk = 5;
    const r = attentionHead(X, { ...base, dk });
    const T = X.length;
    expect(shape(r.Wq)).toEqual([D_MODEL, dk]);
    expect(shape(r.Wk)).toEqual([D_MODEL, dk]);
    expect(shape(r.Wv)).toEqual([D_MODEL, dk]);
    expect(shape(r.Q)).toEqual([T, dk]);
    expect(shape(r.K)).toEqual([T, dk]);
    expect(shape(r.V)).toEqual([T, dk]);
    expect(shape(r.raw)).toEqual([T, T]);
    expect(shape(r.scores)).toEqual([T, T]);
    expect(shape(r.weights)).toEqual([T, T]);
    expect(shape(r.out)).toEqual([T, dk]);
  });
  it('concatenates heads along the columns', () => {
    for (const h of [1, 2, 4]) {
      const m = multiHead(X, h, { dk: 6, scale: true, causal: false, seed: 2 });
      expect(m.heads).toHaveLength(h);
      expect(shape(m.concat)).toEqual([X.length, h * 6]);
    }
  });
  it('multiplies matrices correctly', () => {
    expect(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])).toEqual([[19, 22], [43, 50]]);
    expect(transpose([[1, 2, 3]])).toEqual([[1], [2], [3]]);
    expect(() => matmul([[1, 2]], [[1, 2]])).toThrow();
  });
  it('uses different weights in different heads', () => {
    const m = multiHead(X, 2, { dk: 4, scale: true, causal: false, seed: 2 });
    expect(m.heads[0].weights).not.toEqual(m.heads[1].weights);
  });
});

describe('softmax', () => {
  it('rows sum to 1', () => {
    for (const scale of [true, false]) {
      for (const causal of [true, false]) {
        const r = attentionHead(X, { ...base, dk: 32, scale, causal });
        for (const s of rowSums(r.weights)) expect(s).toBeCloseTo(1, 12);
      }
    }
  });
  it('is stable for huge scores', () => {
    const A = softmaxRows([[1000, 1001, 999], [-1e4, -1e4, 0]]);
    for (const s of rowSums(A)) expect(s).toBeCloseTo(1, 12);
    expect(A[1][2]).toBeCloseTo(1, 12);
    for (const row of A) for (const v of row) expect(Number.isFinite(v)).toBe(true);
  });
  it('is uniform for equal scores', () => {
    const A = softmaxRows([[2, 2, 2, 2]]);
    expect(A[0]).toEqual([0.25, 0.25, 0.25, 0.25]);
  });
});

describe('causal mask', () => {
  it('sets every weight above the diagonal to exactly 0', () => {
    for (const dk of [2, 8, 64]) {
      for (const scale of [true, false]) {
        const { weights } = attentionHead(X, { ...base, dk, scale, causal: true });
        for (let i = 0; i < weights.length; i++) {
          for (let j = i + 1; j < weights.length; j++) expect(weights[i][j]).toBe(0);
          for (let j = 0; j <= i; j++) expect(weights[i][j]).toBeGreaterThan(0);
        }
        for (const s of rowSums(weights)) expect(s).toBeCloseTo(1, 12);
      }
    }
  });
  it('lets the first token see only itself', () => {
    const { weights } = attentionHead(X, { ...base, causal: true });
    expect(weights[0][0]).toBe(1);
  });
  it('marks hidden scores as -Infinity', () => {
    const m = applyCausalMask([[1, 2], [3, 4]]);
    expect(m).toEqual([[1, -Infinity], [3, 4]]);
  });
  it('does not change the weights of a single-token sentence', () => {
    const x1 = embed(['hi'], 1);
    expect(attentionHead(x1, { ...base, causal: true }).weights).toEqual([[1]]);
  });
});

describe('scaling by sqrt(d_k)', () => {
  const dks = [2, 8, 32, 64];
  // Mean over many seeds and over all rows, so the trend is not one lucky draw.
  const meanOverSeeds = (scale: boolean, dk: number) => {
    let sum = 0;
    const seeds = 150;
    for (let seed = 1; seed <= seeds; seed++) {
      const Xs = embed(sentence, seed);
      sum += meanMaxWeight(attentionHead(Xs, { dk, scale, causal: false, seed, head: 0 }).weights);
    }
    return sum / seeds;
  };

  it('without scaling, the mean max weight grows with d_k', () => {
    const v = dks.map((dk) => meanOverSeeds(false, dk));
    for (let i = 1; i < v.length; i++) expect(v[i]).toBeGreaterThan(v[i - 1] + 0.03);
    expect(v[v.length - 1]).toBeGreaterThan(0.8);
  });

  it('with scaling, the mean max weight stays roughly flat', () => {
    const v = dks.map((dk) => meanOverSeeds(true, dk));
    expect(Math.max(...v) - Math.min(...v)).toBeLessThan(0.08);
    for (const x of v) expect(x).toBeLessThan(0.6);
  });

  it('saturationCurve reports the same trend', () => {
    const c = saturationCurve(embed(sentence, 3), { seed: 3, causal: false }, [2, 64]);
    expect(c[1].unscaled).toBeGreaterThan(c[0].unscaled);
    expect(c[1].unscaled).toBeGreaterThan(c[1].scaled);
  });

  it('saturationCurve matches a direct computation of head 0', () => {
    for (const causal of [false, true]) {
      const Xs = embed(sentence, 9);
      const curve = saturationCurve(Xs, { seed: 9, causal }, [2, 7, 64]);
      for (const p of curve) {
        const o = { dk: p.dk, causal, seed: 9, head: 0 };
        expect(p.scaled).toBeCloseTo(meanMaxWeight(attentionHead(Xs, { ...o, scale: true }).weights), 9);
        expect(p.unscaled).toBeCloseTo(meanMaxWeight(attentionHead(Xs, { ...o, scale: false }).weights), 9);
      }
    }
  });
});

describe('entropy', () => {
  it('is log2(n) for a uniform row and 0 for a one-hot row', () => {
    expect(entropyBits([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(2, 12);
    expect(entropyBits([1, 0, 0])).toBe(0);
  });
});

describe('formatting', () => {
  it('uses a true minus sign and never prints -0.00', () => {
    expect(fmt(-1.234)).toBe('\u22121.23');
    expect(fmt(-0.001)).toBe('0.00');
    expect(fmt(0.5, 3)).toBe('0.500');
    expect(fmt(-Infinity)).toBe('\u2013');
  });
});

describe('real GPT-2 data file', () => {
  const data = JSON.parse(gpt2Raw);

  it('is under 400 KB', () => {
    expect(new TextEncoder().encode(gpt2Raw).length).toBeLessThan(400 * 1024);
  });
  it('has 12 layers x 12 heads for every prompt, with the right row lengths', () => {
    expect(data.meta.layers).toBe(12);
    expect(data.meta.heads).toBe(12);
    expect(data.prompts.length).toBeGreaterThanOrEqual(3);
    for (const p of data.prompts) {
      const n = p.tokens.length;
      expect(p.attn).toHaveLength(12);
      for (const layer of p.attn) {
        expect(layer).toHaveLength(12);
        for (const flat of layer) {
          const M = decodeCausalHead(flat, n);
          for (const s of rowSums(M)) expect(s).toBeCloseTo(1, 9);
        }
      }
    }
  });
});
