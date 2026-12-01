import { describe, it, expect } from 'vitest';
import {
  mulberry32,
  randNormal,
  createLln,
  runTrials,
  llnTruth,
  llnEstimate,
  llnBand,
  type SourceSpec,
  sourceMoments,
  sampleSource,
  sampleMeans,
  meanSd,
  histogram,
  normalPdf,
  lnGamma,
  betaPdf,
  betaCdf,
  betaQuantile,
  betaMean,
  betaUpdate,
  credibleInterval,
  likelihoodDensity,
  ols,
  sseFor,
  makePreset,
  normalizeRow,
  setRowEntry,
  stationary,
  stepChain,
  isIrreducible,
  tvDistance,
} from './logic';

describe('mulberry32', () => {
  it('gives the same sequence for the same seed', () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    for (let i = 0; i < 50; i++) expect(a()).toBe(b());
  });
  it('gives different sequences for different seeds', () => {
    expect(mulberry32(1)()).not.toBe(mulberry32(2)());
  });
  it('stays in [0, 1) with mean near 0.5', () => {
    const r = mulberry32(7);
    let s = 0;
    for (let i = 0; i < 20000; i++) {
      const v = r();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
      s += v;
    }
    expect(Math.abs(s / 20000 - 0.5)).toBeLessThan(0.01);
  });
  it('randNormal has mean 0 and variance 1', () => {
    const r = mulberry32(3);
    const xs = Array.from({ length: 40000 }, () => randNormal(r));
    const { mean, sd } = meanSd(xs);
    expect(Math.abs(mean)).toBeLessThan(0.03);
    expect(Math.abs(sd - 1)).toBeLessThan(0.03);
  });
});

describe('law of large numbers', () => {
  it('counts add up to n and the run is repeatable', () => {
    const a = createLln('coin', 0.3, 6, 11);
    const b = createLln('coin', 0.3, 6, 11);
    runTrials(a, 1234);
    runTrials(b, 1000);
    runTrials(b, 234);
    expect(a.n).toBe(1234);
    expect(a.counts.reduce((x, y) => x + y, 0)).toBe(1234);
    expect(a.counts).toEqual(b.counts);
  });
  it('keeps the estimate within 4/sqrt(n) of p in seeded coin runs', () => {
    for (const p of [0.1, 0.5, 0.9]) {
      for (const n of [100, 1000, 10000]) {
        for (let seed = 1; seed <= 6; seed++) {
          const run = createLln('coin', p, 6, seed);
          runTrials(run, n);
          expect(llnTruth(run)).toBe(p);
          expect(Math.abs(llnEstimate(run) - p)).toBeLessThan(4 / Math.sqrt(n));
        }
      }
    }
  });
  it('tracks the chosen face of a fair die', () => {
    for (let seed = 1; seed <= 4; seed++) {
      const run = createLln('die', 0.5, 3, seed);
      runTrials(run, 6000);
      expect(run.counts).toHaveLength(6);
      expect(llnTruth(run)).toBeCloseTo(1 / 6, 12);
      expect(Math.abs(llnEstimate(run) - 1 / 6)).toBeLessThan(4 / Math.sqrt(6000));
    }
  });
  it('records a history that ends at the current n and is sparse for large n', () => {
    const run = createLln('coin', 0.5, 6, 5);
    runTrials(run, 5000);
    expect(run.history[0].n).toBe(1);
    expect(run.history[run.history.length - 1].n).toBe(5000);
    expect(run.history.length).toBeLessThan(400);
  });
  it('shrinks the band like 1/sqrt(n)', () => {
    expect(llnBand(400, 0.5)).toBeCloseTo(2 * 0.5 / 20, 12);
    expect(llnBand(100, 0.5) / llnBand(400, 0.5)).toBeCloseTo(2, 12);
    expect(llnBand(100, 0)).toBe(0);
  });
});

describe('central limit theorem', () => {
  const specs: SourceSpec[] = [
    { id: 'uniform' },
    { id: 'exponential' },
    { id: 'bimodal' },
    { id: 'bernoulli', p: 0.3 },
  ];
  it('reports exact source moments', () => {
    expect(sourceMoments({ id: 'uniform' })).toMatchObject({ mean: 0.5 });
    expect(sourceMoments({ id: 'uniform' }).variance).toBeCloseTo(1 / 12, 12);
    expect(sourceMoments({ id: 'exponential' })).toMatchObject({ mean: 1, variance: 1 });
    const b = sourceMoments({ id: 'bernoulli', p: 0.3 });
    expect(b.mean).toBeCloseTo(0.3, 12);
    expect(b.variance).toBeCloseTo(0.21, 12);
  });
  for (const spec of specs) {
    it(`draws from ${spec.id} with the stated mean and variance`, () => {
      const rng = mulberry32(99);
      const xs = Array.from({ length: 120000 }, () => sampleSource(spec, rng));
      const m = sourceMoments(spec);
      const s = meanSd(xs);
      expect(Math.abs(s.mean - m.mean)).toBeLessThan(0.02 * Math.max(1, m.sd) + 0.01);
      expect(Math.abs(s.sd * s.sd / m.variance - 1)).toBeLessThan(0.04);
    });
    for (const n of [1, 5, 30]) {
      it(`has Var(sample mean) close to sigma^2/n for ${spec.id}, n = ${n}`, () => {
        const rng = mulberry32(2024 + n);
        const means = sampleMeans(spec, n, 20000, rng);
        const m = sourceMoments(spec);
        const s = meanSd(means);
        expect(Math.abs((s.sd * s.sd) / (m.variance / n) - 1)).toBeLessThan(0.08);
        expect(Math.abs(s.mean - m.mean)).toBeLessThan(4 * m.sd / Math.sqrt(n * 20000));
      });
    }
  }
  it('builds a histogram whose density integrates to 1', () => {
    const rng = mulberry32(5);
    const xs = sampleMeans({ id: 'uniform' }, 3, 5000, rng);
    const h = histogram(xs, 0, 1, 25);
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(5000);
    const w = 1 / 25;
    expect(h.density.reduce((a, b) => a + b * w, 0)).toBeCloseTo(1, 10);
  });
  it('evaluates the normal density', () => {
    expect(normalPdf(0, 0, 1)).toBeCloseTo(1 / Math.sqrt(2 * Math.PI), 12);
    expect(normalPdf(2, 2, 0.5)).toBeCloseTo(1 / (0.5 * Math.sqrt(2 * Math.PI)), 12);
  });
});

describe('beta distribution', () => {
  it('adds heads to alpha and tails to beta', () => {
    expect(betaUpdate(2, 8, 7, 3)).toEqual({ alpha: 9, beta: 11 });
    expect(betaUpdate(1, 1, 0, 0)).toEqual({ alpha: 1, beta: 1 });
    const post = betaUpdate(20, 20, 30, 10);
    expect(betaMean(post.alpha, post.beta)).toBeCloseTo(50 / 80, 12);
  });
  it('computes log gamma', () => {
    expect(lnGamma(5)).toBeCloseTo(Math.log(24), 10);
    expect(lnGamma(0.5)).toBeCloseTo(Math.log(Math.sqrt(Math.PI)), 10);
  });
  it('has a pdf that integrates to 1', () => {
    for (const [a, b] of [[2, 8], [8, 2], [20, 20], [1, 1], [5.5, 3.2]]) {
      let s = 0;
      const N = 20000;
      for (let i = 0; i < N; i++) s += betaPdf((i + 0.5) / N, a, b) / N;
      expect(s).toBeCloseTo(1, 4);
    }
  });
  it('matches closed forms for the cdf', () => {
    expect(betaCdf(0.3, 1, 1)).toBeCloseTo(0.3, 12);
    expect(betaCdf(0.3, 2, 2)).toBeCloseTo(3 * 0.09 - 2 * 0.027, 10);
    expect(betaCdf(0.5, 7, 7)).toBeCloseTo(0.5, 10);
    expect(betaCdf(0, 3, 4)).toBe(0);
    expect(betaCdf(1, 3, 4)).toBe(1);
  });
  it('inverts the cdf', () => {
    for (const q of [0.025, 0.5, 0.975]) {
      const x = betaQuantile(q, 9, 11);
      expect(betaCdf(x, 9, 11)).toBeCloseTo(q, 10);
    }
  });
  it('gives [0.025, 0.975] for the 95% interval of Beta(1,1)', () => {
    const [lo, hi] = credibleInterval(1, 1, 0.95);
    expect(lo).toBeCloseTo(0.025, 8);
    expect(hi).toBeCloseTo(0.975, 8);
  });
  it('gives an equal-tailed interval with the right coverage', () => {
    const [lo, hi] = credibleInterval(9, 11, 0.95);
    expect(betaCdf(lo, 9, 11)).toBeCloseTo(0.025, 8);
    expect(betaCdf(hi, 9, 11)).toBeCloseTo(0.975, 8);
    const [l2, h2] = credibleInterval(20, 20, 0.95);
    expect(l2 + h2).toBeCloseTo(1, 8);
    // Beta(2,2): solve 3x^2 - 2x^3 = 0.025
    const [l3] = credibleInterval(2, 2, 0.95);
    expect(3 * l3 * l3 - 2 * l3 ** 3).toBeCloseTo(0.025, 8);
  });
  it('narrows the interval as data arrives', () => {
    const w = (h: number, t: number) => {
      const p = betaUpdate(1, 1, h, t);
      const [lo, hi] = credibleInterval(p.alpha, p.beta);
      return hi - lo;
    };
    expect(w(50, 50)).toBeLessThan(w(5, 5));
    expect(w(500, 500)).toBeLessThan(w(50, 50));
  });
  it('uses a normalised likelihood that equals Beta(h+1, t+1)', () => {
    expect(likelihoodDensity(0.4, 3, 2)).toBeCloseTo(betaPdf(0.4, 4, 3), 12);
    expect(likelihoodDensity(0.4, 0, 0)).toBeCloseTo(1, 12);
  });
});

describe('least squares', () => {
  const pts = [
    { x: 1, y: 2 },
    { x: 2, y: 4 },
    { x: 3, y: 5 },
    { x: 4, y: 4 },
    { x: 5, y: 5 },
  ];
  it('fits slope 0.6 and intercept 2.2 on the textbook example', () => {
    const f = ols(pts)!;
    expect(f.slope).toBeCloseTo(0.6, 12);
    expect(f.intercept).toBeCloseTo(2.2, 12);
    expect(f.sse).toBeCloseTo(2.4, 12);
    expect(f.sst).toBeCloseTo(6, 12);
    expect(f.r2).toBeCloseTo(0.6, 12);
  });
  it('has the smallest SSE of any line', () => {
    const f = ols(pts)!;
    expect(sseFor(pts, f.slope, f.intercept)).toBeCloseTo(f.sse, 12);
    const rng = mulberry32(8);
    for (let i = 0; i < 200; i++) {
      const m = f.slope + (rng() - 0.5) * 2;
      const b = f.intercept + (rng() - 0.5) * 4;
      expect(sseFor(pts, m, b)).toBeGreaterThanOrEqual(f.sse - 1e-12);
    }
  });
  it('recovers an exact line with R^2 = 1', () => {
    const line = [0, 1, 2, 3].map((x) => ({ x, y: 3 * x - 1 }));
    const f = ols(line)!;
    expect(f.slope).toBeCloseTo(3, 12);
    expect(f.intercept).toBeCloseTo(-1, 12);
    expect(f.r2).toBeCloseTo(1, 12);
  });
  it('returns null when a line is undefined', () => {
    expect(ols([])).toBeNull();
    expect(ols([{ x: 1, y: 1 }])).toBeNull();
    expect(ols([{ x: 2, y: 1 }, { x: 2, y: 5 }])).toBeNull();
  });
  it('builds seeded presets inside the 0 to 10 box', () => {
    for (const name of ['noisy', 'outlier', 'none'] as const) {
      const a = makePreset(name, 4);
      const b = makePreset(name, 4);
      expect(a).toEqual(b);
      expect(a.length).toBeGreaterThanOrEqual(8);
      expect(a.length).toBeLessThanOrEqual(30);
      for (const p of a) {
        expect(p.x).toBeGreaterThanOrEqual(0);
        expect(p.x).toBeLessThanOrEqual(10);
        expect(p.y).toBeGreaterThanOrEqual(0);
        expect(p.y).toBeLessThanOrEqual(10);
      }
    }
    const noisy = ols(makePreset('noisy', 4))!;
    const none = ols(makePreset('none', 4))!;
    expect(noisy.r2).toBeGreaterThan(0.6);
    expect(none.r2).toBeLessThan(0.3);
  });
});

describe('markov chains', () => {
  it('normalises rows', () => {
    expect(normalizeRow([1, 1, 2])).toEqual([0.25, 0.25, 0.5]);
    const z = normalizeRow([0, 0, 0, 0]);
    expect(z).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(normalizeRow([-1, 2])).toEqual([0, 1]);
  });
  it('keeps the typed entry and rescales the rest of the row', () => {
    const r = setRowEntry([0.5, 0.3, 0.2], 0, 0.8);
    expect(r[0]).toBeCloseTo(0.8, 12);
    expect(r[1]).toBeCloseTo(0.12, 12);
    expect(r[2]).toBeCloseTo(0.08, 12);
    expect(r.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const spread = setRowEntry([1, 0, 0], 0, 0.4);
    expect(spread[0]).toBeCloseTo(0.4, 12);
    expect(spread[1]).toBeCloseTo(0.3, 12);
    expect(spread[2]).toBeCloseTo(0.3, 12);
    expect(setRowEntry([0.2, 0.8], 1, 1)).toEqual([0, 1]);
    expect(setRowEntry([0.2, 0.8], 1, 7)).toEqual([0, 1]);
  });
  it('finds the stationary distribution of a 2-state chain', () => {
    const a = 0.3;
    const b = 0.6;
    const pi = stationary([[1 - a, a], [b, 1 - b]]);
    expect(pi[0]).toBeCloseTo(b / (a + b), 9);
    expect(pi[1]).toBeCloseTo(a / (a + b), 9);
  });
  it('returns a vector that the chain leaves unchanged', () => {
    const P = [
      [0.1, 0.6, 0.2, 0.1],
      [0.3, 0.3, 0.2, 0.2],
      [0.25, 0.25, 0.25, 0.25],
      [0.7, 0.1, 0.1, 0.1],
    ];
    const pi = stationary(P);
    expect(pi.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    for (let j = 0; j < 4; j++) {
      let s = 0;
      for (let i = 0; i < 4; i++) s += pi[i] * P[i][j];
      expect(s).toBeCloseTo(pi[j], 9);
    }
  });
  it('handles a periodic cycle', () => {
    const pi = stationary([[0, 1, 0], [0, 0, 1], [1, 0, 0]]);
    for (const v of pi) expect(v).toBeCloseTo(1 / 3, 9);
  });
  it('detects chains that are not irreducible', () => {
    expect(isIrreducible([[0.5, 0.5], [0.5, 0.5]])).toBe(true);
    expect(isIrreducible([[1, 0], [0.5, 0.5]])).toBe(false);
  });
  it('walks the chain so that visit frequencies approach the stationary distribution', () => {
    const P = [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]];
    const rng = mulberry32(17);
    const counts = [0, 0, 0];
    let s = 0;
    const N = 60000;
    for (let i = 0; i < N; i++) {
      s = stepChain(P, s, rng);
      counts[s]++;
    }
    const freq = counts.map((c) => c / N);
    expect(tvDistance(freq, stationary(P))).toBeLessThan(0.02);
  });
  it('measures total variation distance', () => {
    expect(tvDistance([1, 0], [0, 1])).toBe(1);
    expect(tvDistance([0.5, 0.5], [0.5, 0.5])).toBe(0);
  });
});
