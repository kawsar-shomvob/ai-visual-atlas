import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CONFIG,
  DOMAIN,
  FEATURES,
  History,
  Network,
  PRESETS,
  Session,
  bce,
  buildFeatures,
  generateDataset,
  gradientCheck,
  mulberry32,
  splitIndices,
  type Activation,
  type DatasetKind,
  type FeatureId,
  type Regularizer,
  type SessionConfig,
} from './logic';

const KINDS: DatasetKind[] = ['circle', 'xor', 'gauss', 'spiral'];

function cfg(patch: Partial<SessionConfig>): SessionConfig {
  return { ...DEFAULT_CONFIG, ...patch };
}

/** Train until the train accuracy target is met or the epoch budget ends. */
function trainUntil(s: Session, target: number, maxEpochs: number): number {
  for (let e = 0; e < maxEpochs; e++) {
    s.runEpoch();
    if (s.last.trainAcc >= target) return s.epoch;
  }
  return s.epoch;
}

describe('mulberry32', () => {
  it('gives the same sequence for the same seed', () => {
    const a = mulberry32(42);
    const b = mulberry32(42);
    for (let i = 0; i < 50; i++) expect(a()).toBe(b());
  });
  it('differs between seeds and stays in [0, 1)', () => {
    const a = mulberry32(1);
    const b = mulberry32(2);
    let same = 0;
    for (let i = 0; i < 200; i++) {
      const x = a();
      const y = b();
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
      if (x === y) same++;
    }
    expect(same).toBe(0);
  });
});

describe('datasets', () => {
  it.each(KINDS)('%s is reproducible, balanced and inside the domain', (kind) => {
    for (const noise of [0, 0.25, 0.5]) {
      const a = generateDataset(kind, 400, noise, 7);
      const b = generateDataset(kind, 400, noise, 7);
      expect(Array.from(a.xs)).toEqual(Array.from(b.xs));
      expect(Array.from(a.ys)).toEqual(Array.from(b.ys));
      let pos = 0;
      for (let i = 0; i < a.n; i++) {
        pos += a.ys[i];
        expect(Math.abs(a.xs[2 * i])).toBeLessThanOrEqual(DOMAIN);
        expect(Math.abs(a.xs[2 * i + 1])).toBeLessThanOrEqual(DOMAIN);
      }
      expect(pos).toBe(200);
    }
  });

  it('changes with the seed', () => {
    const a = generateDataset('circle', 100, 0, 1);
    const b = generateDataset('circle', 100, 0, 2);
    expect(Array.from(a.xs)).not.toEqual(Array.from(b.xs));
  });

  it('circle: class A is inside radius 2.5 and class B outside radius 3.5 without noise', () => {
    const d = generateDataset('circle', 400, 0, 3);
    for (let i = 0; i < d.n; i++) {
      const r = Math.hypot(d.xs[2 * i], d.xs[2 * i + 1]);
      if (d.ys[i] === 1) expect(r).toBeLessThanOrEqual(2.5 + 1e-9);
      else expect(r).toBeGreaterThanOrEqual(3.5 - 1e-9);
    }
  });

  it('xor: class A has x1 and x2 with the same sign without noise', () => {
    const d = generateDataset('xor', 400, 0, 3);
    for (let i = 0; i < d.n; i++) {
      const same = d.xs[2 * i] * d.xs[2 * i + 1] > 0;
      expect(same).toBe(d.ys[i] === 1);
    }
  });

  it('gauss: noise widens the clusters', () => {
    const spread = (noise: number) => {
      const d = generateDataset('gauss', 400, noise, 5);
      let s = 0;
      for (let i = 0; i < d.n; i++) {
        const cx = d.ys[i] === 1 ? 2.5 : -2.5;
        s += (d.xs[2 * i] - cx) ** 2;
      }
      return Math.sqrt(s / d.n);
    };
    expect(spread(0.5)).toBeGreaterThan(spread(0) * 2);
  });

  it('noise moves points off the clean positions', () => {
    const clean = generateDataset('spiral', 200, 0, 9);
    const noisy = generateDataset('spiral', 200, 0.3, 9);
    let moved = 0;
    for (let i = 0; i < 400; i++) if (clean.xs[i] !== noisy.xs[i]) moved++;
    expect(moved).toBeGreaterThan(300);
  });
});

describe('split and features', () => {
  it('splits every index exactly once and keeps the order stable', () => {
    const a = splitIndices(400, 0.5, 11);
    expect(a.train.length).toBe(200);
    expect(a.test.length).toBe(200);
    const seen = new Set([...a.train, ...a.test]);
    expect(seen.size).toBe(400);
    const b = splitIndices(400, 0.8, 11);
    expect(b.train.length).toBe(320);
    expect(Array.from(b.train.slice(0, 200))).toEqual(Array.from(a.train));
  });

  it('never returns an empty side', () => {
    expect(splitIndices(400, 0, 1).train.length).toBeGreaterThanOrEqual(1);
    expect(splitIndices(400, 1, 1).test.length).toBeGreaterThanOrEqual(1);
  });

  it('builds scaled feature rows', () => {
    const xs = new Float64Array([3, -6, 0, 0.5]);
    const ids: FeatureId[] = ['x1', 'x2', 'x1sq', 'x1x2', 'sinx2'];
    const F = buildFeatures(xs, 2, ids);
    expect(F.length).toBe(10);
    expect(F[0]).toBeCloseTo(0.5, 12);
    expect(F[1]).toBeCloseTo(-1, 12);
    expect(F[2]).toBeCloseTo(9 / 36, 12);
    expect(F[3]).toBeCloseTo(-18 / 36, 12);
    expect(F[4]).toBeCloseTo(Math.sin(-6), 12);
    expect(FEATURES.length).toBe(7);
  });
});

describe('loss', () => {
  it('cross-entropy is stable for large logits', () => {
    expect(bce(800, 1)).toBeCloseTo(0, 12);
    expect(bce(-800, 0)).toBeCloseTo(0, 12);
    expect(bce(800, 0)).toBeCloseTo(800, 6);
    expect(Number.isFinite(bce(-800, 1))).toBe(true);
    expect(bce(0, 1)).toBeCloseTo(Math.LN2, 12);
  });
});

describe('gradient check', () => {
  const acts: Activation[] = ['tanh', 'sigmoid', 'linear', 'relu'];
  const regs: Array<[Regularizer, number]> = [
    ['none', 0],
    ['l1', 0.05],
    ['l2', 0.1],
  ];
  for (const act of acts) {
    for (const [reg, lambda] of regs) {
      it(`matches numerical differentiation: ${act}, ${reg}`, () => {
        const rng = mulberry32(5);
        const net = new Network([3, 4, 3, 1], act, rng);
        // Larger weights give larger, better-conditioned gradients.
        for (const w of net.W) for (let i = 0; i < w.length; i++) w[i] *= 2;
        for (const b of net.B) for (let i = 0; i < b.length; i++) b[i] = rng() - 0.5;
        const n = 6;
        const X = new Float64Array(n * 3);
        const Y = new Float64Array(n);
        for (let i = 0; i < n * 3; i++) X[i] = rng() * 2 - 1;
        for (let i = 0; i < n; i++) Y[i] = i % 2;
        const idx = Int32Array.from({ length: n }, (_, i) => i);
        const err = gradientCheck(net, X, Y, idx, reg, lambda);
        expect(err.count).toBe(net.parameterCount());
        expect(err.maxRelError).toBeLessThan(1e-5);
      });
    }
  }

  it('also holds with no hidden layer and with six layers', () => {
    for (const sizes of [[2, 1], [2, 3, 3, 3, 3, 3, 3, 1]]) {
      const rng = mulberry32(8);
      const net = new Network(sizes, 'tanh', rng);
      const X = Float64Array.from({ length: 8 }, () => rng() * 2 - 1);
      const Y = Float64Array.from([1, 0, 1, 0]);
      const idx = Int32Array.from([0, 1, 2, 3]);
      expect(gradientCheck(net, X, Y, idx, 'l2', 0.01).maxRelError).toBeLessThan(1e-5);
    }
  });
});

describe('training', () => {
  it('XOR with one hidden layer of 4 tanh neurons reaches 95% train accuracy (fixed seed)', () => {
    const s = new Session(
      cfg({ dataset: 'xor', noise: 0, features: ['x1', 'x2'], hidden: [4], activation: 'tanh', learningRate: 0.03, batchSize: 10, seed: 1 }),
    );
    const epochs = trainUntil(s, 0.95, 600);
    expect(s.last.trainAcc).toBeGreaterThanOrEqual(0.95);
    expect(epochs).toBeLessThan(600);
  });

  it('XOR with one hidden layer of 4 tanh neurons works across several seeds', () => {
    for (const seed of [2, 3, 4, 5, 6]) {
      const s = new Session(
        cfg({ dataset: 'xor', noise: 0, features: ['x1', 'x2'], hidden: [4], activation: 'tanh', learningRate: 0.03, batchSize: 10, seed }),
      );
      trainUntil(s, 0.95, 1500);
      expect(s.last.trainAcc, `seed ${seed}`).toBeGreaterThanOrEqual(0.95);
    }
  });

  it('XOR with no hidden layer and only x1, x2 stays near chance', () => {
    const s = new Session(
      cfg({ dataset: 'xor', noise: 0, features: ['x1', 'x2'], hidden: [], learningRate: 0.03, batchSize: 10, seed: 1 }),
    );
    for (let e = 0; e < 300; e++) s.runEpoch();
    expect(s.last.trainAcc).toBeLessThan(0.7);
  });

  it('XOR with only x1*x2 and no hidden layer is solved', () => {
    const s = new Session(
      cfg({ dataset: 'xor', noise: 0, features: ['x1x2'], hidden: [], learningRate: 0.03, batchSize: 10, seed: 1 }),
    );
    const epochs = trainUntil(s, 0.95, 300);
    expect(epochs).toBeGreaterThan(1);
    expect(s.last.trainAcc).toBeGreaterThanOrEqual(0.95);
  });

  it('circle with x1^2 and x2^2 and no hidden layer reaches 95% train accuracy', () => {
    const s = new Session(
      cfg({ dataset: 'circle', noise: 0, features: ['x1sq', 'x2sq'], hidden: [], learningRate: 0.03, batchSize: 10, seed: 1 }),
    );
    const epochs = trainUntil(s, 0.95, 300);
    expect(s.last.trainAcc).toBeGreaterThanOrEqual(0.95);
    expect(epochs).toBeLessThan(300);
  });

  it('loss falls while training a small network', () => {
    const s = new Session(cfg({ dataset: 'circle', noise: 0.05, seed: 4 }));
    const start = s.last.trainLoss;
    for (let e = 0; e < 200; e++) s.runEpoch();
    expect(s.last.trainLoss).toBeLessThan(start);
  });

  it('flags divergence instead of returning NaN silently', () => {
    const s = new Session(
      cfg({ dataset: 'circle', noise: 0, features: ['x1sq', 'x2sq', 'x1x2'], hidden: [8, 8, 8], activation: 'linear', learningRate: 10, batchSize: 1, seed: 1 }),
    );
    for (let e = 0; e < 200 && !s.diverged; e++) s.runEpoch();
    expect(s.diverged).toBe(true);
  });

  it('L2 shrinks the weights compared with no regularisation', () => {
    const base = { dataset: 'circle' as const, noise: 0.1, seed: 3, learningRate: 0.05 };
    const plain = new Session(cfg({ ...base, regularizer: 'none' }));
    const l2 = new Session(cfg({ ...base, regularizer: 'l2', lambda: 0.3 }));
    for (let e = 0; e < 150; e++) {
      plain.runEpoch();
      l2.runEpoch();
    }
    const norm = (s: Session) => s.net.W.reduce((t, w) => t + w.reduce((u, v) => u + v * v, 0), 0);
    expect(norm(l2)).toBeLessThan(norm(plain));
  });

  it('L1 pulls the total weight size below the unregularised run', () => {
    const base = { dataset: 'circle' as const, noise: 0.1, seed: 3, learningRate: 0.05 };
    const plain = new Session(cfg({ ...base, regularizer: 'none' }));
    const l1 = new Session(cfg({ ...base, regularizer: 'l1', lambda: 0.1 }));
    for (let e = 0; e < 150; e++) {
      plain.runEpoch();
      l1.runEpoch();
    }
    expect(l1.net.penalty('l1')).toBeLessThan(plain.net.penalty('l1'));
  });

  it('L1 shrinks a weight at a constant rate and L2 in proportion to its size', () => {
    // One input, no hidden layer, a weight set by hand and no data gradient: a single sample
    // whose feature is 0 gives a zero data gradient for the weight.
    const make = (reg: Regularizer) => {
      const net = new Network([1, 1], 'tanh', mulberry32(1));
      net.W[0][0] = 2;
      const X = Float64Array.from([0]);
      const Y = Float64Array.from([1]);
      const idx = Int32Array.from([0]);
      for (let i = 0; i < 10; i++) {
        net.computeGradient(X, Y, idx, 0, 1, reg, 0.5);
        net.applyGradient(0.1);
      }
      return net.W[0][0];
    };
    expect(make('l1')).toBeCloseTo(2 - 10 * 0.1 * 0.5, 12);
    expect(make('l2')).toBeCloseTo(2 * Math.pow(1 - 0.1 * 0.5, 10), 12);
  });
});

describe('presets', () => {
  for (const p of PRESETS) {
    it(`"${p.label}" reaches ${Math.round(p.targetAccuracy * 100)}% train accuracy within ${p.maxEpochs} epochs`, () => {
      const s = new Session(cfg(p.config));
      trainUntil(s, p.targetAccuracy, p.maxEpochs);
      expect(s.last.trainAcc).toBeGreaterThanOrEqual(p.targetAccuracy);
    });
  }
});

describe('session', () => {
  it('Reset replays the same training run', () => {
    const s = new Session(cfg({ seed: 21 }));
    for (let e = 0; e < 30; e++) s.runEpoch();
    const first = { ...s.last };
    const w0 = Array.from(s.net.W[0]);
    s.reset();
    expect(s.epoch).toBe(0);
    for (let e = 0; e < 30; e++) s.runEpoch();
    expect(s.last).toEqual(first);
    expect(Array.from(s.net.W[0])).toEqual(w0);
  });

  it('update keeps training on learning-rate changes and resets on structure changes', () => {
    const s = new Session(cfg({ seed: 2 }));
    for (let e = 0; e < 5; e++) s.runEpoch();
    expect(s.update({ learningRate: 0.3, batchSize: 4, regularizer: 'l2', lambda: 0.01 })).toBe(false);
    expect(s.epoch).toBe(5);
    expect(s.update({ hidden: [3] })).toBe(true);
    expect(s.epoch).toBe(0);
    expect(s.net.sizes).toEqual([s.cfg.features.length, 3, 1]);
    for (let e = 0; e < 3; e++) s.runEpoch();
    expect(s.update({ features: ['x1', 'x2', 'x1sq'] })).toBe(true);
    expect(s.net.sizes[0]).toBe(3);
    expect(s.update({ trainFraction: 0.8 })).toBe(true);
    expect(s.trainIdx.length).toBe(320);
    expect(s.update({ seed: 99 })).toBe(true);
    expect(s.update({ activation: 'relu' })).toBe(true);
  });

  it('keeps the same points when only the split changes', () => {
    const s = new Session(cfg({ seed: 6 }));
    const before = Array.from(s.data.xs);
    s.update({ trainFraction: 0.3 });
    expect(Array.from(s.data.xs)).toEqual(before);
  });

  it('records a history that stays bounded', () => {
    const h = new History();
    for (let e = 0; e <= 50000; e++) h.push(e, 1 / (1 + e), 1 / (1 + e));
    expect(h.epochs.length).toBeLessThanOrEqual(2000);
    expect(h.epochs[0]).toBe(0);
    expect(h.stride).toBeGreaterThan(1);
    for (let i = 1; i < h.epochs.length; i++) expect(h.epochs[i]).toBeGreaterThan(h.epochs[i - 1]);
  });

  it('batch size larger than the training set still trains', () => {
    const s = new Session(cfg({ batchSize: 30, trainFraction: 0.1, seed: 2 }));
    expect(s.trainIdx.length).toBe(40);
    s.runEpoch();
    expect(s.epoch).toBe(1);
  });
});
