// Embedding projector maths: PCA, exact t-SNE, nearest neighbours. No library, no DOM.
// Runs in Node, so the tests exercise exactly what the browser runs.

export type Metric = 'cosine' | 'euclidean';

// ---------- seeded random numbers ----------

/** mulberry32: a small seeded PRNG. The same seed always gives the same stream. */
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

/** One standard normal draw (Box-Muller). */
export function gaussian(rng: () => number): number {
  let u = 0;
  while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

// ---------- PCA ----------

export interface Pca {
  n: number;
  d: number;
  /** Number of components computed. */
  k: number;
  mean: Float64Array;
  /** k unit vectors of length d, strongest first. */
  components: Float64Array[];
  /** Variance of the data along each component (sample variance, n - 1). */
  eigenvalues: number[];
  /** eigenvalue / total variance, for each component. */
  explained: number[];
  totalVariance: number;
  /** n x k scores: the centred data projected on each component, row-major. */
  scores: Float64Array;
}

const EXPLICIT_COVARIANCE_MAX_DIMS = 256;

/**
 * Principal component analysis by power iteration with deflation.
 * Centre the data, build the covariance, and find the strongest direction by
 * repeated multiplication. Each later direction is kept orthogonal to the earlier ones.
 * `x` is n x d, row-major. Returns the first `k` components.
 */
export function pca(x: ArrayLike<number>, n: number, d: number, k = 3, seed = 1): Pca {
  if (n < 1 || d < 1) throw new Error('PCA needs at least one point and one dimension.');
  k = Math.max(1, Math.min(k, d));
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += x[i * d + j];
  for (let j = 0; j < d; j++) mean[j] /= n;

  const xc = new Float64Array(n * d);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const v = x[i * d + j] - mean[j];
      xc[i * d + j] = v;
      sumSq += v * v;
    }
  }
  const denom = Math.max(1, n - 1);
  const totalVariance = sumSq / denom;

  // v -> C v, where C is the covariance matrix.
  let multiply: (v: Float64Array, out: Float64Array) => void;
  if (d <= EXPLICIT_COVARIANCE_MAX_DIMS) {
    const cov = new Float64Array(d * d);
    for (let i = 0; i < n; i++) {
      const row = i * d;
      for (let a = 0; a < d; a++) {
        const va = xc[row + a];
        if (va === 0) continue;
        for (let b = a; b < d; b++) cov[a * d + b] += va * xc[row + b];
      }
    }
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) {
        const v = cov[a * d + b] / denom;
        cov[a * d + b] = v;
        cov[b * d + a] = v;
      }
    }
    multiply = (v, out) => {
      for (let a = 0; a < d; a++) {
        let s = 0;
        for (let b = 0; b < d; b++) s += cov[a * d + b] * v[b];
        out[a] = s;
      }
    };
  } else {
    const tmp = new Float64Array(n);
    multiply = (v, out) => {
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < d; j++) s += xc[i * d + j] * v[j];
        tmp[i] = s;
      }
      out.fill(0);
      for (let i = 0; i < n; i++) {
        const t = tmp[i];
        for (let j = 0; j < d; j++) out[j] += xc[i * d + j] * t;
      }
      for (let j = 0; j < d; j++) out[j] /= denom;
    };
  }

  const rng = mulberry32(seed);
  // Wide data uses the slower implicit product, so give it fewer rounds.
  const maxIterations = d <= EXPLICIT_COVARIANCE_MAX_DIMS ? 2000 : 300;
  const components: Float64Array[] = [];
  const eigenvalues: number[] = [];
  const w = new Float64Array(d);
  const orthogonalise = (v: Float64Array) => {
    for (const c of components) {
      let dot = 0;
      for (let j = 0; j < d; j++) dot += v[j] * c[j];
      for (let j = 0; j < d; j++) v[j] -= dot * c[j];
    }
  };
  const normalise = (v: Float64Array): number => {
    let s = 0;
    for (let j = 0; j < d; j++) s += v[j] * v[j];
    const len = Math.sqrt(s);
    if (len > 0) for (let j = 0; j < d; j++) v[j] /= len;
    return len;
  };

  for (let c = 0; c < k; c++) {
    const v = new Float64Array(d);
    for (let j = 0; j < d; j++) v[j] = gaussian(rng);
    orthogonalise(v);
    if (normalise(v) === 0) v[c % d] = 1;
    let lambda = 0;
    for (let iter = 0; iter < maxIterations; iter++) {
      multiply(v, w);
      orthogonalise(w);
      const len = normalise(w);
      if (len <= 1e-12 * Math.max(totalVariance, 1e-300)) {
        lambda = 0;
        break;
      }
      let diff = 0;
      for (let j = 0; j < d; j++) {
        const e = w[j] - v[j];
        diff += e * e;
      }
      v.set(w);
      lambda = len;
      if (diff < 1e-26) break;
    }
    // Fix the sign so the output does not flip between runs: the largest entry is positive.
    let big = 0;
    for (let j = 1; j < d; j++) if (Math.abs(v[j]) > Math.abs(v[big])) big = j;
    if (v[big] < 0) for (let j = 0; j < d; j++) v[j] = -v[j];
    components.push(v);
    eigenvalues.push(lambda);
  }

  const scores = new Float64Array(n * k);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < k; c++) {
      let s = 0;
      const comp = components[c];
      for (let j = 0; j < d; j++) s += xc[i * d + j] * comp[j];
      scores[i * k + c] = s;
    }
  }
  const explained = eigenvalues.map((e) => (totalVariance > 0 ? e / totalVariance : 0));
  return { n, d, k, mean, components, eigenvalues, explained, totalVariance, scores };
}

// ---------- t-SNE ----------

export interface TsneOptions {
  perplexity?: number;
  learningRate?: number;
  seed?: number;
  /** Multiplier on the high-dimensional affinities during the first phase. */
  exaggeration?: number;
  /** Iterations of early exaggeration. */
  exaggerationIters?: number;
}

/**
 * Exact t-SNE (van der Maaten and Hinton, 2008), O(n^2) per iteration.
 *
 * Preparation turns distances into affinities P: for each point a binary search finds
 * the Gaussian width that gives the chosen perplexity. Then each iteration moves the
 * 2D points by gradient descent on KL(P || Q), with a Student-t kernel for Q, momentum,
 * per-coordinate gains and early exaggeration.
 *
 * Work is split into slices (`advance`) so a page can run it a few milliseconds per frame.
 */
export class Tsne {
  readonly n: number;
  readonly d: number;
  /** The perplexity actually used: it must stay well below the number of points. */
  readonly perplexity: number;
  /** Step size. It can be changed while the layout runs. */
  learningRate: number;
  readonly seed: number;
  /** n x 2 embedding, row-major. Updated in place. */
  readonly y: Float64Array;
  iter = 0;

  private readonly x: Float64Array;
  private readonly p: Float64Array;
  private rowsDone = 0;
  private symmetrised = false;
  private readonly gains: Float64Array;
  private readonly update: Float64Array;
  private readonly grad: Float64Array;
  private readonly exaggeration: number;
  private readonly exaggerationIters: number;
  private readonly rowDist: Float64Array;

  constructor(x: ArrayLike<number>, n: number, d: number, options: TsneOptions = {}) {
    if (n < 3) throw new Error('t-SNE needs at least 3 points.');
    this.n = n;
    this.d = d;
    this.x = Float64Array.from(x);
    this.perplexity = Math.max(1.1, Math.min(options.perplexity ?? 30, (n - 1) / 3));
    this.learningRate = options.learningRate ?? 200;
    this.seed = options.seed ?? 1;
    this.exaggeration = options.exaggeration ?? 12;
    this.exaggerationIters = options.exaggerationIters ?? 250;
    this.p = new Float64Array(n * n);
    this.rowDist = new Float64Array(n);
    this.gains = new Float64Array(2 * n).fill(1);
    this.update = new Float64Array(2 * n);
    this.grad = new Float64Array(2 * n);
    this.y = new Float64Array(2 * n);
    const rng = mulberry32(this.seed);
    for (let i = 0; i < 2 * n; i++) this.y[i] = gaussian(rng) * 1e-4;
  }

  /** True once the affinities are ready and iterations can run. */
  get ready(): boolean {
    return this.rowsDone >= this.n;
  }

  /** Fraction of the preparation done, 0 to 1. */
  get progress(): number {
    return this.rowsDone / this.n;
  }

  /** Sum of all affinities. It is 1 once preparation has finished. */
  affinitySum(): number {
    let s = 0;
    for (let i = 0; i < this.p.length; i++) s += this.p[i];
    return s;
  }

  /**
   * Runs for about `budgetMs`: first the preparation, then iterations. Always does some
   * work, so a call never stalls. Returns how many iterations ran in this slice.
   */
  advance(budgetMs: number, maxIterations = Infinity, now: () => number = () => performance.now()): number {
    const start = now();
    let iterations = 0;
    while (!this.ready) {
      this.prepareRow(this.rowsDone++);
      if (this.ready) break;
      if (now() - start >= budgetMs) return 0;
    }
    this.finishPreparation();
    do {
      this.step();
      iterations++;
    } while (iterations < maxIterations && now() - start < budgetMs);
    return iterations;
  }

  /** Runs preparation and `count` iterations without any time limit. For tests and scripts. */
  run(count: number): void {
    while (!this.ready) this.prepareRow(this.rowsDone++);
    this.finishPreparation();
    for (let i = 0; i < count; i++) this.step();
  }

  private prepareRow(i: number): void {
    const { n, d, x, p, rowDist: dist } = this;
    const base = i * n;
    const xi = i * d;
    let dmin = Infinity;
    let total = 0;
    for (let j = 0; j < n; j++) {
      if (j === i) {
        dist[j] = 0;
        continue;
      }
      let s = 0;
      const xj = j * d;
      for (let k = 0; k < d; k++) {
        const diff = x[xi + k] - x[xj + k];
        s += diff * diff;
      }
      dist[j] = s;
      if (s < dmin) dmin = s;
    }
    // Shifting every distance by the smallest one leaves the affinities unchanged
    // and keeps exp() away from underflow.
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      dist[j] -= dmin;
      total += dist[j];
    }
    const target = Math.log(this.perplexity);
    let beta = total > 0 ? (n - 1) / total : 1;
    let lo = 0;
    let hi = Infinity;
    for (let tries = 0; tries < 80; tries++) {
      let sum = 0;
      let sumDp = 0;
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const e = Math.exp(-beta * dist[j]);
        sum += e;
        sumDp += dist[j] * e;
      }
      const entropy = Math.log(sum) + (beta * sumDp) / sum;
      const diff = entropy - target;
      if (Math.abs(diff) < 1e-6) break;
      if (diff > 0) {
        lo = beta;
        beta = hi === Infinity ? beta * 2 : (beta + hi) / 2;
      } else {
        hi = beta;
        beta = (beta + lo) / 2;
      }
    }
    let sum = 0;
    for (let j = 0; j < n; j++) {
      if (j === i) {
        p[base + j] = 0;
        continue;
      }
      const e = Math.exp(-beta * dist[j]);
      p[base + j] = e;
      sum += e;
    }
    for (let j = 0; j < n; j++) p[base + j] /= sum;
  }

  /** Makes P symmetric and normalises it so that all entries sum to 1. Runs once. */
  private finishPreparation(): void {
    if (this.symmetrised) return;
    this.symmetrised = true;
    const { n, p } = this;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const v = (p[i * n + j] + p[j * n + i]) / (2 * n);
        p[i * n + j] = v;
        p[j * n + i] = v;
      }
    }
  }

  /** One gradient-descent iteration. Preparation must be finished. */
  step(): void {
    if (!this.symmetrised) throw new Error('t-SNE: call advance() or run() before step().');
    const { n, y, p, grad, gains, update } = this;
    const exaggeration = this.iter < this.exaggerationIters ? this.exaggeration : 1;
    const momentum = this.iter < this.exaggerationIters ? 0.5 : 0.8;

    let z = 0;
    for (let i = 0; i < n; i++) {
      const yi0 = y[2 * i];
      const yi1 = y[2 * i + 1];
      for (let j = i + 1; j < n; j++) {
        const dx = yi0 - y[2 * j];
        const dy = yi1 - y[2 * j + 1];
        z += 1 / (1 + dx * dx + dy * dy);
      }
    }
    const invZ = 1 / (2 * z);

    grad.fill(0);
    for (let i = 0; i < n; i++) {
      const yi0 = y[2 * i];
      const yi1 = y[2 * i + 1];
      const row = i * n;
      let g0 = 0;
      let g1 = 0;
      for (let j = i + 1; j < n; j++) {
        const dx = yi0 - y[2 * j];
        const dy = yi1 - y[2 * j + 1];
        const w = 1 / (1 + dx * dx + dy * dy);
        const m = (exaggeration * p[row + j] - w * invZ) * w;
        g0 += m * dx;
        g1 += m * dy;
        grad[2 * j] -= m * dx;
        grad[2 * j + 1] -= m * dy;
      }
      grad[2 * i] += g0;
      grad[2 * i + 1] += g1;
    }

    const lr = this.learningRate;
    let c0 = 0;
    let c1 = 0;
    for (let c = 0; c < 2 * n; c++) {
      const g = 4 * grad[c];
      const u = update[c];
      gains[c] = g > 0 === u > 0 ? Math.max(gains[c] * 0.8, 0.01) : gains[c] + 0.2;
      update[c] = momentum * u - lr * gains[c] * g;
      y[c] += update[c];
      if (c % 2 === 0) c0 += y[c];
      else c1 += y[c];
    }
    c0 /= n;
    c1 /= n;
    for (let i = 0; i < n; i++) {
      y[2 * i] -= c0;
      y[2 * i + 1] -= c1;
    }
    this.iter++;
  }

  /** KL(P || Q) for the current embedding. Costs about one iteration. */
  klDivergence(): number {
    const { n, y, p } = this;
    let z = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = y[2 * i] - y[2 * j];
        const dy = y[2 * i + 1] - y[2 * j + 1];
        z += 1 / (1 + dx * dx + dy * dy);
      }
    }
    z *= 2;
    let kl = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const pij = p[i * n + j];
        if (pij <= 0) continue;
        const dx = y[2 * i] - y[2 * j];
        const dy = y[2 * i + 1] - y[2 * j + 1];
        const q = 1 / (1 + dx * dx + dy * dy) / z;
        kl += 2 * pij * Math.log(pij / Math.max(q, 1e-300));
      }
    }
    return kl;
  }
}

// ---------- neighbours ----------

export interface Neighbour {
  index: number;
  /** Euclidean distance, or 1 - cosine similarity. */
  distance: number;
}

/** The `k` nearest points to point `index` in the original space, nearest first. The point itself is excluded. */
export function nearestNeighbours(x: ArrayLike<number>, n: number, d: number, index: number, k: number, metric: Metric): Neighbour[] {
  const found: Neighbour[] = [];
  const a = index * d;
  let normA = 0;
  if (metric === 'cosine') for (let j = 0; j < d; j++) normA += x[a + j] * x[a + j];
  normA = Math.sqrt(normA);
  for (let i = 0; i < n; i++) {
    if (i === index) continue;
    const b = i * d;
    let distance: number;
    if (metric === 'euclidean') {
      let s = 0;
      for (let j = 0; j < d; j++) {
        const diff = x[a + j] - x[b + j];
        s += diff * diff;
      }
      distance = Math.sqrt(s);
    } else {
      let dot = 0;
      let normB = 0;
      for (let j = 0; j < d; j++) {
        dot += x[a + j] * x[b + j];
        normB += x[b + j] * x[b + j];
      }
      const denom = normA * Math.sqrt(normB);
      distance = denom > 0 ? 1 - dot / denom : 1;
    }
    found.push({ index: i, distance });
  }
  found.sort((p, q) => p.distance - q.distance || p.index - q.index);
  return found.slice(0, Math.max(0, k));
}

/** Leave-one-out k-nearest-neighbour accuracy of `labels` in a low-dimensional layout. */
export function knnAccuracy(points: ArrayLike<number>, n: number, dims: number, labels: ArrayLike<number>, k = 5): number {
  let correct = 0;
  for (let i = 0; i < n; i++) {
    const votes = new Map<number, number>();
    for (const nb of nearestNeighbours(points, n, dims, i, k, 'euclidean')) {
      votes.set(labels[nb.index], (votes.get(labels[nb.index]) ?? 0) + 1);
    }
    let best = -1;
    let bestVotes = -1;
    for (const [label, count] of votes) {
      if (count > bestVotes) {
        best = label;
        bestVotes = count;
      }
    }
    if (best === labels[i]) correct++;
  }
  return correct / n;
}
