import { describe, it, expect } from 'vitest';
import {
  DIM,
  makeTokens,
  makeRouter,
  softmax,
  topK,
  route,
  capacityFor,
  applyCapacity,
  loadFractions,
  meanProbs,
  auxLoss,
  trainRouter,
  defaultLr,
  cloneRouter,
  moeParams,
  type Pick,
} from './logic';

const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

describe('softmax', () => {
  it('sums to 1 and keeps the order', () => {
    const p = softmax([2, 1, 0.5, -1]);
    expect(sum(p)).toBeCloseTo(1, 12);
    expect(p[0]).toBeGreaterThan(p[1]);
    expect(p[1]).toBeGreaterThan(p[2]);
    expect(p[2]).toBeGreaterThan(p[3]);
  });
  it('stays finite for large logits', () => {
    const p = softmax([1000, 999, 0]);
    expect(sum(p)).toBeCloseTo(1, 12);
    expect(p.every(Number.isFinite)).toBe(true);
  });
});

describe('top-k selection', () => {
  const probs = [0.1, 0.4, 0.05, 0.3, 0.15];
  it('picks the k largest indices, largest first', () => {
    expect(topK(probs, 2).experts).toEqual([1, 3]);
    expect(topK(probs, 3).experts).toEqual([1, 3, 4]);
    expect(topK(probs, 1).experts).toEqual([1]);
  });
  it('renormalises the gate weights so they sum to 1', () => {
    const { gates } = topK(probs, 2);
    expect(gates[0]).toBeCloseTo(0.4 / 0.7, 12);
    expect(gates[1]).toBeCloseTo(0.3 / 0.7, 12);
    expect(sum(gates)).toBeCloseTo(1, 12);
    expect(topK(probs, 1).gates).toEqual([1]);
    expect(sum(topK(probs, 4).gates)).toBeCloseTo(1, 12);
  });
  it('breaks ties by the lower index and clamps k to the number of experts', () => {
    expect(topK([0.25, 0.25, 0.25, 0.25], 2).experts).toEqual([0, 1]);
    expect(topK([0.6, 0.4], 4).experts).toEqual([0, 1]);
  });
});

describe('tokens and router', () => {
  it('is repeatable and keeps earlier tokens when N grows', () => {
    const a = makeTokens(7, 16);
    const b = makeTokens(7, 32);
    expect(b.slice(0, 16)).toEqual(a);
    expect(makeTokens(8, 16)).not.toEqual(a);
  });
  it('gives each token a label, a cluster and a feature vector', () => {
    const t = makeTokens(3, 64);
    expect(t).toHaveLength(64);
    expect(new Set(t.map((x) => x.label)).size).toBe(64);
    for (const tok of t) {
      expect(tok.label.length).toBeGreaterThan(0);
      expect(tok.x).toHaveLength(DIM);
      expect(tok.cluster).toBeGreaterThanOrEqual(0);
    }
  });
  it('puts tokens of one cluster closer together than tokens of different clusters', () => {
    const t = makeTokens(5, 64);
    const d = (a: number[], b: number[]) => Math.hypot(...a.map((v, i) => v - b[i]));
    let within = 0;
    let wn = 0;
    let between = 0;
    let bn = 0;
    for (let i = 0; i < t.length; i++) {
      for (let j = i + 1; j < t.length; j++) {
        if (t[i].cluster === t[j].cluster) {
          within += d(t[i].x, t[j].x);
          wn++;
        } else {
          between += d(t[i].x, t[j].x);
          bn++;
        }
      }
    }
    expect(within / wn).toBeLessThan(0.7 * (between / bn));
  });
  it('keeps the first router rows when E grows', () => {
    const a = makeRouter(9, 4);
    const b = makeRouter(9, 8);
    expect(b.W.slice(0, 4)).toEqual(a.W);
    expect(b.W).toHaveLength(8);
    expect(b.W[0]).toHaveLength(DIM);
  });
});

describe('routing', () => {
  const tokens = makeTokens(1, 24);
  const w = makeRouter(1, 8);
  it('gives probabilities that sum to 1 and k picks per token', () => {
    for (const k of [1, 2, 3, 4]) {
      const r = route(tokens, w, { k, noise: 0, seed: 1 });
      expect(r.probs).toHaveLength(24);
      for (let t = 0; t < 24; t++) {
        expect(sum(r.probs[t])).toBeCloseTo(1, 10);
        expect(r.picks[t].experts).toHaveLength(k);
        expect(sum(r.picks[t].gates)).toBeCloseTo(1, 10);
        expect(r.picks[t].experts).toEqual(topK(r.probs[t], k).experts);
      }
      expect(sum(r.load)).toBe(24 * k);
    }
  });
  it('counts each token once per chosen expert', () => {
    const r = route(tokens, w, { k: 2, noise: 0, seed: 1 });
    const manual = new Array(8).fill(0);
    for (const p of r.picks) for (const e of p.experts) manual[e]++;
    expect(r.load).toEqual(manual);
  });
  it('is repeatable with noise and changes picks when noise is large', () => {
    const a = route(tokens, w, { k: 2, noise: 1.5, seed: 4 });
    const b = route(tokens, w, { k: 2, noise: 1.5, seed: 4 });
    expect(a.load).toEqual(b.load);
    expect(a.probs).toEqual(b.probs);
    const clean = route(tokens, w, { k: 2, noise: 0, seed: 4 });
    const changed = a.picks.filter((p, t) => p.experts.join() !== clean.picks[t].experts.join()).length;
    expect(changed).toBeGreaterThan(0);
  });
  it('sends tokens of one cluster to similar experts', () => {
    // Share of tokens that sit on the most popular expert of their own cluster (k = 1).
    // Random routing over 8 experts would give about 0.3 here.
    for (const seed of [1, 2, 3]) {
      const toks = makeTokens(seed, 64);
      const r = route(toks, makeRouter(seed, 8), { k: 1, noise: 0, seed });
      let together = 0;
      for (let c = 0; c < 5; c++) {
        const m = new Map<number, number>();
        toks.forEach((tok, t) => {
          if (tok.cluster !== c) return;
          const e = r.picks[t].experts[0];
          m.set(e, (m.get(e) ?? 0) + 1);
        });
        together += m.size ? Math.max(...m.values()) : 0;
      }
      expect(together / 64).toBeGreaterThan(0.65);
    }
  });
});

describe('capacity and dropped tokens', () => {
  it('computes capacity = ceil(cf * N * k / E)', () => {
    expect(capacityFor(1, 16, 2, 8)).toBe(4);
    expect(capacityFor(1.25, 16, 2, 8)).toBe(5);
    expect(capacityFor(1.5, 10, 1, 4)).toBe(4);
    expect(capacityFor(1.1, 20, 1, 11)).toBe(2);
    expect(capacityFor(0.5, 16, 1, 8)).toBe(1);
    expect(capacityFor(0.01, 16, 1, 8)).toBe(1);
  });
  const pick = (experts: number[]): Pick => ({ experts, gates: experts.map(() => 1 / experts.length) });
  it('drops tokens that arrive after an expert is full (k = 1)', () => {
    const picks = [0, 0, 0, 0, 0, 0].map((e) => pick([e]));
    const r = applyCapacity(picks, 2, 4);
    expect(r.kept.map((k) => k[0])).toEqual([true, true, true, true, false, false]);
    expect(r.droppedAssignments).toBe(2);
    expect(r.droppedTokens).toBe(2);
    expect(r.keptLoad).toEqual([4, 0]);
    expect(r.droppedLoad).toEqual([2, 0]);
  });
  it('keeps a token alive when another chosen expert still has room (k = 2)', () => {
    const picks = [pick([0, 1]), pick([0, 1]), pick([0, 2]), pick([0, 2])];
    const r = applyCapacity(picks, 3, 2);
    expect(r.droppedAssignments).toBe(2);
    expect(r.droppedTokens).toBe(0);
    expect(r.keptLoad).toEqual([2, 2, 2]);
  });
  it('counts a token as dropped only when all its experts are full', () => {
    const picks = [pick([0, 1]), pick([0, 1]), pick([0, 1])];
    const r = applyCapacity(picks, 2, 1);
    expect(r.droppedAssignments).toBe(4);
    expect(r.droppedTokens).toBe(2);
  });
  it('drops nothing when capacity covers the load', () => {
    const picks = [pick([0]), pick([1]), pick([0])];
    const r = applyCapacity(picks, 2, 2);
    expect(r.droppedAssignments).toBe(0);
    expect(r.droppedTokens).toBe(0);
  });
  it('drops fewer tokens as the capacity factor grows', () => {
    const tokens = makeTokens(2, 32);
    const w = makeRouter(2, 8);
    const r = route(tokens, w, { k: 2, noise: 0, seed: 2 });
    const dropped = (cf: number) => applyCapacity(r.picks, 8, capacityFor(cf, 32, 2, 8)).droppedAssignments;
    expect(dropped(1)).toBeGreaterThanOrEqual(dropped(1.5));
    expect(dropped(1.5)).toBeGreaterThanOrEqual(dropped(3));
    expect(dropped(8)).toBe(0);
  });
});

describe('auxiliary load-balancing loss', () => {
  it('equals alpha when f = P = 1/E (the minimum)', () => {
    for (const E of [2, 4, 8, 16]) {
      const u = new Array(E).fill(1 / E);
      expect(auxLoss(u, u, 0.01)).toBeCloseTo(0.01, 12);
      expect(auxLoss(u, u, 0.5)).toBeCloseTo(0.5, 12);
    }
  });
  it('grows when routing is imbalanced', () => {
    const E = 8;
    const u = new Array(E).fill(1 / E);
    const skew = (s: number) => {
      const v = new Array(E).fill((1 - s) / (E - 1));
      v[0] = s;
      return v;
    };
    let prev = auxLoss(u, u, 0.01);
    for (const s of [0.2, 0.4, 0.6, 0.8, 1]) {
      const l = auxLoss(skew(s), skew(s), 0.01);
      expect(l).toBeGreaterThan(prev);
      prev = l;
    }
    expect(auxLoss(skew(1), skew(1), 0.01)).toBeCloseTo(0.01 * E, 12);
  });
  it('derives f from the load and P from the probabilities', () => {
    expect(loadFractions([4, 2, 2, 0])).toEqual([0.5, 0.25, 0.25, 0]);
    const P = meanProbs([[0.5, 0.5], [0.9, 0.1]]);
    expect(P[0]).toBeCloseTo(0.7, 12);
    expect(P[1]).toBeCloseTo(0.3, 12);
  });
});

describe('training the router to balance', () => {
  const cases: [number, number, number, number][] = [
    // seed, N, E, k. Each starts clearly imbalanced.
    [1, 16, 8, 2],
    [2, 16, 8, 1],
    [3, 32, 8, 2],
    [4, 24, 4, 1],
    [5, 64, 16, 2],
    [6, 8, 2, 1],
    [7, 48, 12, 4],
  ];
  for (const [seed, N, E, k] of cases) {
    it(`reduces the aux loss (seed ${seed}, N ${N}, E ${E}, k ${k})`, () => {
      const tokens = makeTokens(seed, N);
      const w = makeRouter(seed, E);
      const before = cloneRouter(w);
      const { losses } = trainRouter(tokens, w, { k, noise: 0, seed }, 48, defaultLr(E));
      expect(losses).toHaveLength(49);
      expect(losses[0]).toBeGreaterThan(1.05);
      expect(losses[losses.length - 1]).toBeLessThan(losses[0]);
      expect(w.W).not.toEqual(before.W);
    });
  }
  it('brings the default setup close to the minimum of 1', () => {
    const tokens = makeTokens(1, 16);
    const w = makeRouter(1, 8);
    const { losses } = trainRouter(tokens, w, { k: 2, noise: 0, seed: 1 }, 48, defaultLr(8));
    expect(losses[0]).toBeGreaterThan(1.2);
    expect(losses[48]).toBeLessThan(1.1);
  });
  it('evens out the load on the default setup', () => {
    const tokens = makeTokens(1, 16);
    const w = makeRouter(1, 8);
    const cv = (xs: number[]) => {
      const m = sum(xs) / xs.length;
      return Math.sqrt(sum(xs.map((x) => (x - m) ** 2)) / xs.length) / m;
    };
    const cfg = { k: 2, noise: 0, seed: 1 };
    const before = route(tokens, w, cfg).load;
    trainRouter(tokens, w, cfg, 48, defaultLr(8));
    const after = route(tokens, w, cfg).load;
    expect(cv(after)).toBeLessThan(cv(before));
  });
  it('never lets one step raise the loss by more than 10%', () => {
    for (const [seed, N, E, k] of [[14, 16, 10, 1], [5, 64, 16, 2], [3, 32, 8, 2]] as const) {
      const tokens = makeTokens(seed, N);
      const w = makeRouter(seed, E);
      const { losses } = trainRouter(tokens, w, { k, noise: 0, seed }, 48, defaultLr(E));
      for (let i = 1; i < losses.length; i++) expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] * 1.1 + 1e-9);
    }
  });
  it('is repeatable', () => {
    const run = () => {
      const w = makeRouter(2, 8);
      return trainRouter(makeTokens(2, 16), w, { k: 2, noise: 0.5, seed: 2 }, 20, defaultLr(8)).losses;
    };
    expect(run()).toEqual(run());
  });
});

describe('active versus total parameters', () => {
  it('adds shared and expert parameters', () => {
    const r = moeParams({ shared: 2, perExpert: 1, experts: 8, topK: 2 });
    expect(r.total).toBe(10);
    expect(r.active).toBe(4);
    expect(r.fraction).toBeCloseTo(0.4, 12);
  });
  it('uses every expert when k = E and clamps k to E', () => {
    expect(moeParams({ shared: 1, perExpert: 1, experts: 4, topK: 4 }).fraction).toBe(1);
    expect(moeParams({ shared: 1, perExpert: 1, experts: 4, topK: 9 }).active).toBe(5);
  });
  it('handles an empty model', () => {
    const r = moeParams({ shared: 0, perExpert: 0, experts: 8, topK: 2 });
    expect(r.total).toBe(0);
    expect(r.fraction).toBe(0);
  });
});
