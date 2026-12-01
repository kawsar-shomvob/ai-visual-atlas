import { describe, expect, it } from 'vitest';
import raw from '../../../public/data/sampling/gpt2-next-token.json?raw';
import {
  argmax,
  entropyBits,
  fullVocabProbs,
  minPKeep,
  mulberry32,
  orderDesc,
  renormalise,
  runPipeline,
  sampleIndex,
  sampleMany,
  softmax,
  topKKeep,
  topPKeep,
  viewToken,
  type SamplingData,
} from './logic';

const data = JSON.parse(raw) as SamplingData;
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
const logitsOf = (i: number) => data.prompts[i].top.map((t) => t.logit);

describe('softmax', () => {
  it('sums to 1 and keeps the order of the logits', () => {
    const p = softmax([2, 1, 0.5, -3]);
    expect(sum(p)).toBeCloseTo(1, 12);
    expect(p[0]).toBeGreaterThan(p[1]);
    expect(p[1]).toBeGreaterThan(p[2]);
    expect(p[2]).toBeGreaterThan(p[3]);
  });
  it('matches a hand calculation', () => {
    const p = softmax([0, Math.log(3)]);
    expect(p[0]).toBeCloseTo(0.25, 12);
    expect(p[1]).toBeCloseTo(0.75, 12);
  });
  it('does not overflow on large logits', () => {
    const p = softmax([1000, 999, 0]);
    expect(sum(p)).toBeCloseTo(1, 12);
    expect(p.every(Number.isFinite)).toBe(true);
  });
  it('gives the argmax probability close to 1 as temperature goes to 0', () => {
    const l = logitsOf(0);
    const top = argmax(l);
    let prev = 0;
    for (const t of [1, 0.3, 0.1, 0.02, 0.005]) {
      const p = softmax(l, t)[top];
      expect(p).toBeGreaterThan(prev);
      prev = p;
    }
    expect(softmax(l, 0.005)[top]).toBeGreaterThan(0.999);
    expect(softmax(l, 0)[top]).toBe(1);
    expect(softmax(l, 1e-12)[top]).toBe(1);
  });
  it('flattens toward uniform as temperature grows', () => {
    const p = softmax([3, 0, -3], 1e6);
    for (const v of p) expect(v).toBeCloseTo(1 / 3, 4);
  });
  it('raises entropy with temperature', () => {
    const l = logitsOf(1);
    expect(entropyBits(softmax(l, 2))).toBeGreaterThan(entropyBits(softmax(l, 1)));
    expect(entropyBits(softmax(l, 1))).toBeGreaterThan(entropyBits(softmax(l, 0.3)));
  });
});

describe('top-k', () => {
  const p = softmax(logitsOf(0));
  it('keeps exactly k tokens, the k most likely', () => {
    for (const k of [1, 2, 5, 20, 50]) {
      const keep = topKKeep(p, k);
      expect(keep.filter(Boolean)).toHaveLength(k);
      const order = orderDesc(p);
      order.slice(0, k).forEach((i) => expect(keep[i]).toBe(true));
    }
  });
  it('keeps everything when k is larger than the list, and at least one token for k < 1', () => {
    expect(topKKeep(p, 500).every(Boolean)).toBe(true);
    expect(topKKeep(p, 0).filter(Boolean)).toHaveLength(1);
  });
  it('breaks ties by index', () => {
    const keep = topKKeep([0.25, 0.25, 0.25, 0.25], 2);
    expect(keep).toEqual([true, true, false, false]);
  });
});

describe('top-p', () => {
  it('keeps the smallest set whose cumulative probability reaches p', () => {
    const p = [0.5, 0.3, 0.1, 0.06, 0.04];
    expect(topPKeep(p, 0.5)).toEqual([true, false, false, false, false]);
    expect(topPKeep(p, 0.51)).toEqual([true, true, false, false, false]);
    expect(topPKeep(p, 0.8)).toEqual([true, true, false, false, false]);
    expect(topPKeep(p, 0.85)).toEqual([true, true, true, false, false]);
    expect(topPKeep(p, 1)).toEqual([true, true, true, true, true]);
  });
  it('is not fooled by floating point at the boundary', () => {
    const p = [0.7, 0.2, 0.1];
    expect(topPKeep(p, 0.9)).toEqual([true, true, false]);
  });
  it('is minimal and sufficient on real distributions', () => {
    for (let i = 0; i < data.prompts.length; i++) {
      const p = softmax(logitsOf(i), 0.8);
      for (const top of [0.1, 0.5, 0.9, 0.95, 1]) {
        const keep = topPKeep(p, top);
        const kept = orderDesc(p).filter((j) => keep[j]);
        const mass = sum(kept.map((j) => p[j]));
        expect(mass).toBeGreaterThanOrEqual(top - 1e-9);
        // drop the least likely kept token: it must fall short of p (smallest set)
        const without = mass - p[kept[kept.length - 1]];
        if (kept.length > 1) expect(without).toBeLessThan(top);
      }
    }
  });
  it('always keeps at least the top token', () => {
    const p = softmax(logitsOf(2));
    expect(topPKeep(p, 0.0001).filter(Boolean)).toHaveLength(1);
  });
});

describe('min-p', () => {
  it('keeps tokens at least minP times as likely as the top token', () => {
    const p = [0.5, 0.3, 0.1, 0.06, 0.04];
    expect(minPKeep(p, 0.2)).toEqual([true, true, true, false, false]);
    expect(minPKeep(p, 0)).toEqual([true, true, true, true, true]);
    expect(minPKeep(p, 1)).toEqual([true, false, false, false, false]);
  });
});

describe('renormalise', () => {
  it('sums to 1 and keeps the ratios', () => {
    const p = [0.4, 0.3, 0.2, 0.1];
    const q = renormalise(p, [true, true, false, false]);
    expect(sum(q)).toBeCloseTo(1, 12);
    expect(q[0] / q[1]).toBeCloseTo(0.4 / 0.3, 12);
    expect(q[2]).toBe(0);
  });
  it('throws when nothing is kept', () => {
    expect(() => renormalise([0.5, 0.5], [false, false])).toThrow();
  });
});

describe('pipeline', () => {
  it('every stage sums to 1', () => {
    for (let i = 0; i < data.prompts.length; i++) {
      for (const s of [
        { temperature: 1, topK: null, topP: null, minP: null },
        { temperature: 0.7, topK: 10, topP: 0.9, minP: null },
        { temperature: 1.5, topK: 40, topP: 0.5, minP: 0.1 },
        { temperature: 0.1, topK: 1, topP: 0.1, minP: 0.5 },
      ]) {
        const r = runPipeline(logitsOf(i), s);
        expect(r.stages).toHaveLength(5);
        for (const st of r.stages) expect(sum(st.probs)).toBeCloseTo(1, 10);
        expect(sum(r.final)).toBeCloseTo(1, 10);
      }
    }
  });
  it('with everything off, the final distribution is the temperature softmax', () => {
    const l = logitsOf(3);
    const r = runPipeline(l, { temperature: 0.8, topK: null, topP: null, minP: null });
    expect(r.final).toEqual(softmax(l, 0.8));
    expect(r.stages.map((s) => s.active)).toEqual([true, true, false, false, false]);
  });
  it('top-k keeps exactly k tokens in the pipeline', () => {
    const r = runPipeline(logitsOf(0), { temperature: 1, topK: 7, topP: null, minP: null });
    expect(r.stages[2].kept).toBe(7);
    expect(r.final.filter((v) => v > 0)).toHaveLength(7);
  });
  it('top-p runs on the top-k survivors', () => {
    const r = runPipeline(logitsOf(0), { temperature: 1, topK: 10, topP: 0.5, minP: null });
    expect(r.stages[3].kept).toBeLessThanOrEqual(r.stages[2].kept);
    expect(r.stages[3].kept).toBeGreaterThanOrEqual(1);
  });
  it('never removes the most likely token, so greedy ignores every setting', () => {
    for (let i = 0; i < data.prompts.length; i++) {
      const l = logitsOf(i);
      const top = argmax(l);
      for (const s of [
        { temperature: 0.1, topK: 1, topP: 0.1, minP: 0.9 },
        { temperature: 2, topK: 50, topP: 1, minP: null },
        { temperature: 1, topK: null, topP: null, minP: null },
      ]) {
        const r = runPipeline(l, s);
        expect(argmax(r.final)).toBe(top);
        expect(r.final[top]).toBeGreaterThan(0);
      }
    }
  });
  it('lowering temperature lowers entropy', () => {
    const l = logitsOf(4);
    const h = (t: number) => runPipeline(l, { temperature: t, topK: null, topP: null, minP: null }).stages[1].entropy;
    expect(h(0.3)).toBeLessThan(h(1));
    expect(h(1)).toBeLessThan(h(2));
  });
});

describe('sampling', () => {
  it('is repeatable for the same seed', () => {
    const p = softmax(logitsOf(0));
    const a = sampleMany(p, 50, mulberry32(5)).draws;
    const b = sampleMany(p, 50, mulberry32(5)).draws;
    expect(a).toEqual(b);
    expect(a).not.toEqual(sampleMany(p, 50, mulberry32(6)).draws);
  });
  it('inverts the cumulative sum', () => {
    const p = [0.5, 0.25, 0.25];
    expect(sampleIndex(p, 0)).toBe(0);
    expect(sampleIndex(p, 0.49)).toBe(0);
    expect(sampleIndex(p, 0.5)).toBe(1);
    expect(sampleIndex(p, 0.74)).toBe(1);
    expect(sampleIndex(p, 0.75)).toBe(2);
    expect(sampleIndex(p, 0.999999)).toBe(2);
  });
  it('never draws a token with probability 0', () => {
    const p = renormalise([0.4, 0.3, 0.2, 0.1], [true, false, true, false]);
    const { counts } = sampleMany(p, 5000, mulberry32(2));
    expect(counts[1]).toBe(0);
    expect(counts[3]).toBe(0);
  });
  it('matches the probabilities within 0.02 over 20000 seeded samples', () => {
    for (let i = 0; i < data.prompts.length; i++) {
      const r = runPipeline(logitsOf(i), { temperature: 0.9, topK: 30, topP: 0.95, minP: null });
      const N = 20000;
      const { counts } = sampleMany(r.final, N, mulberry32(1234 + i));
      expect(sum(counts)).toBe(N);
      r.final.forEach((p, j) => expect(Math.abs(counts[j] / N - p)).toBeLessThan(0.02));
    }
  });
});

describe('data file', () => {
  it('holds 5 or more prompts with 50 sorted tokens each', () => {
    expect(data.prompts.length).toBeGreaterThanOrEqual(5);
    for (const p of data.prompts) {
      expect(p.top).toHaveLength(50);
      for (let i = 1; i < p.top.length; i++) expect(p.top[i].logit).toBeLessThanOrEqual(p.top[i - 1].logit);
    }
  });
  it('reports the share of probability held by the kept tokens', () => {
    for (const p of data.prompts) {
      const mass = sum(fullVocabProbs(p));
      expect(mass).toBeCloseTo(p.top50_mass, 3);
      expect(mass).toBeGreaterThan(0);
      expect(mass).toBeLessThanOrEqual(1);
    }
  });
});

describe('token display', () => {
  it('marks a leading space and writes out newlines', () => {
    expect(viewToken(' the')).toEqual({ space: true, text: 'the' });
    expect(viewToken('\n')).toEqual({ space: false, text: '\\n' });
    expect(viewToken(',')).toEqual({ space: false, text: ',' });
  });
});
