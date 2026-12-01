/**
 * Neural network playground: maths only. No DOM, no window.
 *
 * Problem: classify points in the plane. Labels are 0 or 1 (1 = class A, blue; 0 = class B, amber).
 * Model: a fully connected network. Hidden layers use the chosen activation. The output is one
 * sigmoid neuron trained with binary cross-entropy, computed from the logit so it stays stable.
 * Training: mini-batch SGD with a seeded shuffle, Xavier or He initialisation, optional L1/L2
 * penalty on the weights (biases are not penalised).
 */

export type DatasetKind = 'circle' | 'xor' | 'gauss' | 'spiral';
export type Activation = 'tanh' | 'relu' | 'sigmoid' | 'linear';
export type Regularizer = 'none' | 'l1' | 'l2';
export type FeatureId = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2' | 'sinx1' | 'sinx2';

/** Data live in the square [-DOMAIN, DOMAIN] on both axes. */
export const DOMAIN = 6;
const LIMIT = DOMAIN * 0.97;

/* ------------------------------------------------------------------ PRNG */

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

/** Standard normal sample (Box-Muller). Uses two uniforms and keeps no hidden state. */
export function gaussian(rng: () => number): number {
  const u = 1 - rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/* -------------------------------------------------------------- features */

export interface FeatureSpec {
  id: FeatureId;
  /** Plain text label. */
  label: string;
  fn: (x1: number, x2: number) => number;
}

const SQ = DOMAIN * DOMAIN;

/** Each feature is scaled by a fixed constant so it sits roughly in [-1, 1]. */
export const FEATURES: readonly FeatureSpec[] = [
  { id: 'x1', label: 'x1', fn: (a) => a / DOMAIN },
  { id: 'x2', label: 'x2', fn: (_a, b) => b / DOMAIN },
  { id: 'x1sq', label: 'x1²', fn: (a) => (a * a) / SQ },
  { id: 'x2sq', label: 'x2²', fn: (_a, b) => (b * b) / SQ },
  { id: 'x1x2', label: 'x1·x2', fn: (a, b) => (a * b) / SQ },
  { id: 'sinx1', label: 'sin x1', fn: (a) => Math.sin(a) },
  { id: 'sinx2', label: 'sin x2', fn: (_a, b) => Math.sin(b) },
];

export function featureSpec(id: FeatureId): FeatureSpec {
  const f = FEATURES.find((x) => x.id === id);
  if (!f) throw new Error(`Unknown feature ${id}`);
  return f;
}

/** Feature matrix for `count` points stored as (x1, x2) pairs. Row-major, one row per point. */
export function buildFeatures(xs: Float64Array, count: number, ids: readonly FeatureId[]): Float64Array {
  const fns = ids.map((id) => featureSpec(id).fn);
  const nf = fns.length;
  const out = new Float64Array(count * nf);
  for (let p = 0; p < count; p++) {
    const x1 = xs[2 * p];
    const x2 = xs[2 * p + 1];
    for (let k = 0; k < nf; k++) out[p * nf + k] = fns[k](x1, x2);
  }
  return out;
}

/** Cell-centre coordinates of a size x size grid over the domain, in image order (top row first). */
export function gridCoords(size: number): Float64Array {
  const out = new Float64Array(size * size * 2);
  for (let r = 0; r < size; r++) {
    const x2 = DOMAIN - (2 * DOMAIN * (r + 0.5)) / size;
    for (let c = 0; c < size; c++) {
      const i = r * size + c;
      out[2 * i] = -DOMAIN + (2 * DOMAIN * (c + 0.5)) / size;
      out[2 * i + 1] = x2;
    }
  }
  return out;
}

/* -------------------------------------------------------------- datasets */

export interface Dataset {
  n: number;
  /** x1, x2 pairs. */
  xs: Float64Array;
  /** 1 = class A, 0 = class B. */
  ys: Float64Array;
}

export const DATASETS: ReadonlyArray<{ id: DatasetKind; label: string }> = [
  { id: 'circle', label: 'Circle' },
  { id: 'xor', label: 'XOR' },
  { id: 'gauss', label: 'Gaussians' },
  { id: 'spiral', label: 'Spiral' },
];

/**
 * Seeded generator. Classes alternate so they stay balanced.
 * `noise` is 0 to 0.5. For circle, XOR and spiral it is the spread of a Gaussian jitter added to
 * each point (sigma = 2 x noise, in plane units). For the Gaussians it widens each cluster.
 */
export function generateDataset(kind: DatasetKind, n: number, noise: number, seed: number): Dataset {
  const rng = mulberry32(seed);
  const xs = new Float64Array(2 * n);
  const ys = new Float64Array(n);
  const sigma = noise * 2;

  /** Store a point at (x, y) plus jitter, resampling a few times to stay inside the domain. */
  const put = (i: number, x: number, y: number, s: number) => {
    let nx = x;
    let ny = y;
    if (s > 0) {
      for (let t = 0; t < 12; t++) {
        nx = x + gaussian(rng) * s;
        ny = y + gaussian(rng) * s;
        if (Math.abs(nx) <= LIMIT && Math.abs(ny) <= LIMIT) break;
      }
    }
    xs[2 * i] = clamp(nx, -LIMIT, LIMIT);
    xs[2 * i + 1] = clamp(ny, -LIMIT, LIMIT);
  };

  const half = Math.ceil(n / 2);
  for (let i = 0; i < n; i++) {
    const isA = i % 2 === 0;
    ys[i] = isA ? 1 : 0;
    const k = i >> 1;
    switch (kind) {
      case 'circle': {
        const u = rng();
        const r = isA ? 2.5 * Math.sqrt(u) : Math.sqrt(3.5 * 3.5 + u * (5.5 * 5.5 - 3.5 * 3.5));
        const th = rng() * 2 * Math.PI;
        put(i, r * Math.cos(th), r * Math.sin(th), sigma);
        break;
      }
      case 'xor': {
        const s1 = rng() < 0.5 ? -1 : 1;
        const s2 = isA ? s1 : -s1;
        put(i, s1 * (0.5 + 4.7 * rng()), s2 * (0.5 + 4.7 * rng()), sigma);
        break;
      }
      case 'gauss': {
        const c = isA ? 2.5 : -2.5;
        put(i, c, c, 0.7 + noise * 5);
        break;
      }
      case 'spiral': {
        const t = (k + rng()) / half;
        const r = 0.4 + 5.1 * t;
        const th = 3 * Math.PI * t + (isA ? 0 : Math.PI);
        put(i, r * Math.cos(th), r * Math.sin(th), sigma);
        break;
      }
    }
  }
  return { n, xs, ys };
}

/** A seeded shuffle of 0..n-1 cut into train and test. The order depends only on n and seed. */
export function splitIndices(n: number, trainFraction: number, seed: number): { order: Int32Array; train: Int32Array; test: Int32Array } {
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  shuffleInPlace(order, mulberry32((seed ^ 0x9e3779b9) >>> 0));
  const trainCount = clamp(Math.round(n * trainFraction), 1, n - 1);
  return { order, train: order.slice(0, trainCount), test: order.slice(trainCount) };
}

function shuffleInPlace(a: Int32Array, rng: () => number): void {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = a[i];
    a[i] = a[j];
    a[j] = t;
  }
}

/* ---------------------------------------------------------------- losses */

/** Binary cross-entropy from a logit z and a 0/1 label. Stable for any finite z. */
export function bce(z: number, y: number): number {
  return Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z)));
}

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

/* --------------------------------------------------------------- network */

export class Network {
  /** Layer sizes: inputs, hidden layers, then 1 output. */
  readonly sizes: number[];
  readonly activation: Activation;
  /** Number of weight matrices (hidden layers + 1). */
  readonly layers: number;
  /** W[l] connects layer l to layer l+1. Row j holds the weights into neuron j. */
  readonly W: Float64Array[] = [];
  readonly B: Float64Array[] = [];
  readonly gW: Float64Array[] = [];
  readonly gB: Float64Array[] = [];
  /** a[l]: outputs of layer l (a[0] is the input row). z[l]: pre-activations. */
  readonly a: Float64Array[] = [];
  readonly z: Float64Array[] = [];
  private readonly delta: Float64Array[] = [];

  constructor(sizes: number[], activation: Activation, rng: () => number) {
    this.sizes = sizes.slice();
    this.activation = activation;
    this.layers = sizes.length - 1;
    for (let l = 0; l < sizes.length; l++) {
      this.a.push(new Float64Array(sizes[l]));
      this.z.push(new Float64Array(sizes[l]));
      this.delta.push(new Float64Array(sizes[l]));
    }
    for (let l = 0; l < this.layers; l++) {
      const nin = sizes[l];
      const nout = sizes[l + 1];
      // He for weights that feed a ReLU layer, Xavier (Glorot normal) for the rest.
      const feedsRelu = activation === 'relu' && l < this.layers - 1;
      const std = feedsRelu ? Math.sqrt(2 / nin) : Math.sqrt(2 / (nin + nout));
      const w = new Float64Array(nin * nout);
      for (let i = 0; i < w.length; i++) w[i] = gaussian(rng) * std;
      const b = new Float64Array(nout);
      if (feedsRelu) b.fill(0.1); // keeps ReLU units alive at the start
      this.W.push(w);
      this.B.push(b);
      this.gW.push(new Float64Array(w.length));
      this.gB.push(new Float64Array(nout));
    }
  }

  parameterCount(): number {
    let c = 0;
    for (let l = 0; l < this.layers; l++) c += this.W[l].length + this.B[l].length;
    return c;
  }

  /** Forward pass for one input row. Returns P(class A). Fills `a` and `z`. */
  forward(x: ArrayLike<number>, off = 0): number {
    const { sizes, W, B, a, z, layers } = this;
    const a0 = a[0];
    for (let i = 0; i < sizes[0]; i++) a0[i] = x[off + i];
    for (let l = 0; l < layers; l++) {
      const nin = sizes[l];
      const nout = sizes[l + 1];
      const Wl = W[l];
      const bl = B[l];
      const ain = a[l];
      const zl = z[l + 1];
      const aout = a[l + 1];
      const last = l === layers - 1;
      for (let j = 0; j < nout; j++) {
        let s = bl[j];
        const base = j * nin;
        for (let i = 0; i < nin; i++) s += Wl[base + i] * ain[i];
        zl[j] = s;
        if (last) aout[j] = sigmoid(s);
        else {
          switch (this.activation) {
            case 'tanh':
              aout[j] = Math.tanh(s);
              break;
            case 'relu':
              aout[j] = s > 0 ? s : 0;
              break;
            case 'sigmoid':
              aout[j] = sigmoid(s);
              break;
            default:
              aout[j] = s;
          }
        }
      }
    }
    return a[layers][0];
  }

  /** The logit of the last forward pass. */
  logit(): number {
    return this.z[this.layers][0];
  }

  zeroGrad(): void {
    for (let l = 0; l < this.layers; l++) {
      this.gW[l].fill(0);
      this.gB[l].fill(0);
    }
  }

  /** Backprop for the sample of the last forward pass. Adds this sample's gradient to gW and gB. */
  backward(y: number): void {
    const { sizes, W, a, z, gW, gB, delta, layers } = this;
    // dLoss/dLogit for sigmoid + cross-entropy is p - y.
    delta[layers][0] = a[layers][0] - y;
    for (let l = layers - 1; l >= 0; l--) {
      const nin = sizes[l];
      const nout = sizes[l + 1];
      const dout = delta[l + 1];
      const ain = a[l];
      const gWl = gW[l];
      const gBl = gB[l];
      for (let j = 0; j < nout; j++) {
        const g = dout[j];
        gBl[j] += g;
        const base = j * nin;
        for (let i = 0; i < nin; i++) gWl[base + i] += g * ain[i];
      }
      if (l > 0) {
        const din = delta[l];
        const Wl = W[l];
        const zin = z[l];
        for (let i = 0; i < nin; i++) {
          let s = 0;
          for (let j = 0; j < nout; j++) s += Wl[j * nin + i] * dout[j];
          let d: number;
          switch (this.activation) {
            case 'tanh':
              d = 1 - ain[i] * ain[i];
              break;
            case 'relu':
              d = zin[i] > 0 ? 1 : 0;
              break;
            case 'sigmoid':
              d = ain[i] * (1 - ain[i]);
              break;
            default:
              d = 1;
          }
          din[i] = s * d;
        }
      }
    }
  }

  /** Penalty value: L1 = sum |w|, L2 = 0.5 sum w^2. Weights only. */
  penalty(reg: Regularizer): number {
    if (reg === 'none') return 0;
    let s = 0;
    for (const w of this.W) {
      for (let i = 0; i < w.length; i++) s += reg === 'l1' ? Math.abs(w[i]) : 0.5 * w[i] * w[i];
    }
    return s;
  }

  /**
   * Gradient of  mean cross-entropy over rows idx[from..to) + lambda x penalty  into gW and gB.
   * Returns the mean cross-entropy of those rows (without the penalty).
   */
  computeGradient(X: Float64Array, Y: Float64Array, idx: ArrayLike<number>, from: number, to: number, reg: Regularizer, lambda: number): number {
    const nf = this.sizes[0];
    this.zeroGrad();
    let loss = 0;
    for (let k = from; k < to; k++) {
      const s = idx[k];
      this.forward(X, s * nf);
      loss += bce(this.logit(), Y[s]);
      this.backward(Y[s]);
    }
    const inv = 1 / (to - from);
    for (let l = 0; l < this.layers; l++) {
      const gw = this.gW[l];
      const gb = this.gB[l];
      const w = this.W[l];
      for (let i = 0; i < gw.length; i++) {
        let g = gw[i] * inv;
        if (reg === 'l1') g += lambda * Math.sign(w[i]);
        else if (reg === 'l2') g += lambda * w[i];
        gw[i] = g;
      }
      for (let i = 0; i < gb.length; i++) gb[i] *= inv;
    }
    return loss * inv;
  }

  /** Plain gradient descent step with the gradient left in gW and gB. */
  applyGradient(lr: number): void {
    for (let l = 0; l < this.layers; l++) {
      const w = this.W[l];
      const gw = this.gW[l];
      const b = this.B[l];
      const gb = this.gB[l];
      for (let i = 0; i < w.length; i++) w[i] -= lr * gw[i];
      for (let i = 0; i < b.length; i++) b[i] -= lr * gb[i];
    }
  }

  /** Mean data loss and accuracy over the rows in idx. */
  evaluate(X: Float64Array, Y: Float64Array, idx: ArrayLike<number>): { loss: number; accuracy: number } {
    const nf = this.sizes[0];
    let loss = 0;
    let correct = 0;
    for (let k = 0; k < idx.length; k++) {
      const s = idx[k];
      const p = this.forward(X, s * nf);
      loss += bce(this.logit(), Y[s]);
      if (p >= 0.5 === (Y[s] === 1)) correct++;
    }
    return { loss: loss / idx.length, accuracy: correct / idx.length };
  }

  /** Total objective used by the gradient check: mean cross-entropy + lambda x penalty. */
  totalLoss(X: Float64Array, Y: Float64Array, idx: ArrayLike<number>, reg: Regularizer, lambda: number): number {
    return this.evaluate(X, Y, idx).loss + lambda * this.penalty(reg);
  }

  /**
   * Forward pass for `count` rows of F. Writes every layer's outputs into cap[l]
   * (count x sizes[l] values each) when cap is given. Returns nothing: read cap[layers].
   */
  forwardMany(F: Float64Array, count: number, cap: Float64Array[]): void {
    const nf = this.sizes[0];
    for (let p = 0; p < count; p++) {
      this.forward(F, p * nf);
      for (let l = 0; l <= this.layers; l++) {
        const src = this.a[l];
        const n = this.sizes[l];
        const dst = cap[l];
        for (let i = 0; i < n; i++) dst[p * n + i] = src[i];
      }
    }
  }

  /** P(class A) for `count` rows of F. */
  predictMany(F: Float64Array, count: number, out: Float64Array): void {
    const nf = this.sizes[0];
    for (let p = 0; p < count; p++) out[p] = this.forward(F, p * nf);
  }
}

/**
 * Compare backprop with central differences for every parameter.
 * Relative error = |a - n| / max(|a| + |n|, 1e-4). The floor stops rounding noise
 * from dominating when a gradient is almost zero.
 */
export function gradientCheck(
  net: Network,
  X: Float64Array,
  Y: Float64Array,
  idx: Int32Array,
  reg: Regularizer,
  lambda: number,
  eps = 1e-5,
): { maxRelError: number; count: number } {
  net.computeGradient(X, Y, idx, 0, idx.length, reg, lambda);
  let maxRel = 0;
  let count = 0;
  const check = (param: Float64Array, grad: Float64Array) => {
    for (let i = 0; i < param.length; i++) {
      const analytic = grad[i];
      const keep = param[i];
      param[i] = keep + eps;
      const up = net.totalLoss(X, Y, idx, reg, lambda);
      param[i] = keep - eps;
      const down = net.totalLoss(X, Y, idx, reg, lambda);
      param[i] = keep;
      const numeric = (up - down) / (2 * eps);
      const rel = Math.abs(analytic - numeric) / Math.max(Math.abs(analytic) + Math.abs(numeric), 1e-4);
      if (rel > maxRel) maxRel = rel;
      count++;
    }
  };
  // computeGradient left the analytic gradients in gW/gB. totalLoss does not touch them.
  for (let l = 0; l < net.layers; l++) {
    check(net.W[l], net.gW[l]);
    check(net.B[l], net.gB[l]);
  }
  return { maxRelError: maxRel, count };
}

/* --------------------------------------------------------------- history */

const MAX_HISTORY = 2000;

/** Loss history that stays bounded: when full it keeps every second point and doubles the stride. */
export class History {
  stride = 1;
  epochs: number[] = [];
  trainLoss: number[] = [];
  testLoss: number[] = [];

  clear(): void {
    this.stride = 1;
    this.epochs = [];
    this.trainLoss = [];
    this.testLoss = [];
  }

  push(epoch: number, train: number, test: number): void {
    if (epoch % this.stride !== 0) return;
    this.epochs.push(epoch);
    this.trainLoss.push(train);
    this.testLoss.push(test);
    if (this.epochs.length > MAX_HISTORY) {
      const keep = <T>(a: T[]) => a.filter((_, i) => i % 2 === 0);
      this.epochs = keep(this.epochs);
      this.trainLoss = keep(this.trainLoss);
      this.testLoss = keep(this.testLoss);
      this.stride *= 2;
    }
  }
}

/* --------------------------------------------------------------- session */

export interface SessionConfig {
  dataset: DatasetKind;
  /** 0 to 0.5. */
  noise: number;
  /** Share of points used for training, 0.1 to 0.9. */
  trainFraction: number;
  seed: number;
  points: number;
  features: FeatureId[];
  /** Neurons in each hidden layer. */
  hidden: number[];
  activation: Activation;
  learningRate: number;
  batchSize: number;
  regularizer: Regularizer;
  lambda: number;
}

export const DEFAULT_CONFIG: SessionConfig = {
  dataset: 'circle',
  noise: 0.1,
  trainFraction: 0.5,
  seed: 1,
  points: 400,
  features: ['x1', 'x2'],
  hidden: [4, 3],
  activation: 'tanh',
  learningRate: 0.03,
  batchSize: 10,
  regularizer: 'none',
  lambda: 0.01,
};

export interface Stats {
  trainLoss: number;
  testLoss: number;
  trainAcc: number;
  testAcc: number;
}

const sameList = <T>(a: readonly T[], b: readonly T[]) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Data, split, features, network and training loop in one deterministic object. */
export class Session {
  cfg: SessionConfig;
  data: Dataset;
  trainIdx: Int32Array;
  testIdx: Int32Array;
  /** Feature matrix for every point (n x nf). */
  X: Float64Array;
  net: Network;
  epoch = 0;
  diverged = false;
  history = new History();
  last: Stats = { trainLoss: 0, testLoss: 0, trainAcc: 0, testAcc: 0 };
  private trainRng: () => number;
  private shuffled: Int32Array;

  constructor(cfg: SessionConfig) {
    this.cfg = { ...cfg, features: cfg.features.slice(), hidden: cfg.hidden.slice() };
    this.data = generateDataset(cfg.dataset, cfg.points, cfg.noise, cfg.seed);
    const split = splitIndices(cfg.points, cfg.trainFraction, cfg.seed);
    this.trainIdx = split.train;
    this.testIdx = split.test;
    this.shuffled = split.train.slice();
    this.X = buildFeatures(this.data.xs, this.data.n, this.cfg.features);
    this.net = this.makeNetwork();
    this.trainRng = mulberry32(0);
    this.reset();
  }

  private makeNetwork(): Network {
    const sizes = [this.cfg.features.length, ...this.cfg.hidden, 1];
    return new Network(sizes, this.cfg.activation, mulberry32((this.cfg.seed ^ 0x2545f491) >>> 0));
  }

  /** New weights, epoch 0, empty history. Same seed gives the same run. */
  reset(): void {
    this.net = this.makeNetwork();
    this.trainRng = mulberry32((this.cfg.seed ^ 0x85ebca6b) >>> 0);
    this.shuffled = this.trainIdx.slice();
    this.epoch = 0;
    this.diverged = false;
    this.history.clear();
    this.record();
  }

  /**
   * Apply new settings. Learning rate, batch size and regularisation take effect at once.
   * Anything that changes the data, the split, the features or the network resets training.
   * Returns true when training was reset.
   */
  update(patch: Partial<SessionConfig>): boolean {
    const prev = this.cfg;
    const next: SessionConfig = { ...prev, ...patch };
    next.features = (patch.features ?? prev.features).slice();
    next.hidden = (patch.hidden ?? prev.hidden).slice();
    this.cfg = next;
    const dataChanged = next.dataset !== prev.dataset || next.noise !== prev.noise || next.seed !== prev.seed || next.points !== prev.points;
    const splitChanged = next.trainFraction !== prev.trainFraction;
    const featChanged = !sameList(next.features, prev.features);
    const netChanged = !sameList(next.hidden, prev.hidden) || next.activation !== prev.activation;
    if (dataChanged) this.data = generateDataset(next.dataset, next.points, next.noise, next.seed);
    if (dataChanged || splitChanged) {
      const split = splitIndices(next.points, next.trainFraction, next.seed);
      this.trainIdx = split.train;
      this.testIdx = split.test;
    }
    if (dataChanged || featChanged) this.X = buildFeatures(this.data.xs, this.data.n, next.features);
    if (dataChanged || splitChanged || featChanged || netChanged) {
      this.reset();
      return true;
    }
    return false;
  }

  /** One pass over the training set in shuffled mini-batches. */
  runEpoch(): void {
    if (this.diverged) return;
    const { cfg, net } = this;
    const idx = this.shuffled;
    shuffleInPlace(idx, this.trainRng);
    const bs = Math.max(1, Math.min(cfg.batchSize, idx.length));
    for (let s = 0; s < idx.length; s += bs) {
      const e = Math.min(idx.length, s + bs);
      net.computeGradient(this.X, this.data.ys, idx, s, e, cfg.regularizer, cfg.lambda);
      net.applyGradient(cfg.learningRate);
    }
    this.epoch++;
    this.record();
  }

  private record(): void {
    const tr = this.net.evaluate(this.X, this.data.ys, this.trainIdx);
    const te = this.net.evaluate(this.X, this.data.ys, this.testIdx);
    this.last = { trainLoss: tr.loss, testLoss: te.loss, trainAcc: tr.accuracy, testAcc: te.accuracy };
    if (!Number.isFinite(tr.loss) || !Number.isFinite(te.loss)) {
      this.diverged = true;
      return;
    }
    this.history.push(this.epoch, tr.loss, te.loss);
  }
}

/* --------------------------------------------------------------- presets */

export interface Preset {
  id: string;
  label: string;
  /** What to look at once the preset is loaded. */
  hint: string;
  config: Partial<SessionConfig>;
  /** The test suite checks the preset reaches this train accuracy within this many epochs. */
  targetAccuracy: number;
  maxEpochs: number;
}

export const PRESETS: readonly Preset[] = [
  {
    id: 'circle',
    label: 'Circle with x1² and x2²',
    hint: 'Class A sits inside a ring of class B. Squared coordinates turn that ring into a straight line, so no hidden layer is needed.',
    config: { dataset: 'circle', noise: 0.1, seed: 1, features: ['x1sq', 'x2sq'], hidden: [], activation: 'tanh', learningRate: 0.01, batchSize: 10, regularizer: 'none', trainFraction: 0.5 },
    targetAccuracy: 0.95,
    maxEpochs: 400,
  },
  {
    id: 'xor',
    label: 'XOR needs a hidden layer or x1·x2',
    hint: 'No single line separates XOR. One hidden layer can bend the boundary. You can also remove the hidden layer and turn on x1·x2 instead.',
    config: { dataset: 'xor', noise: 0.1, seed: 1, features: ['x1', 'x2'], hidden: [4], activation: 'tanh', learningRate: 0.03, batchSize: 10, regularizer: 'none', trainFraction: 0.5 },
    targetAccuracy: 0.95,
    maxEpochs: 600,
  },
  {
    id: 'spiral',
    label: 'Spiral needs depth',
    hint: 'Two arms wind around each other. A single hidden layer cannot follow the curl. Three stacked layers can, after a few hundred epochs.',
    config: { dataset: 'spiral', noise: 0.1, seed: 1, features: ['x1', 'x2'], hidden: [8, 8, 6], activation: 'tanh', learningRate: 0.06, batchSize: 10, regularizer: 'none', trainFraction: 0.5 },
    targetAccuracy: 0.95,
    maxEpochs: 1200,
  },
];
