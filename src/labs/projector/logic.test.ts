import { describe, expect, it } from 'vitest';
import { categoriesOf, decodeDataset, type Dataset } from './data';
import { Tsne, gaussian, knnAccuracy, mulberry32, nearestNeighbours, pca } from './logic';

// The data files, read as text. Vite resolves this at test time, so no Node typings are needed.
const files = import.meta.glob('../../../public/data/projector/*.json', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const read = (name: string): string => {
  const hit = Object.entries(files).find(([path]) => path.endsWith(`/${name}`));
  if (!hit) throw new Error(`Missing data file ${name}`);
  return hit[1];
};
const load = (name: string): Dataset => decodeDataset(JSON.parse(read(name)));

async function gzipSize(text: string): Promise<number> {
  const stream = new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'));
  return (await new Response(stream).arrayBuffer()).byteLength;
}

/** Gaussian blobs around the given centres, in `d` dimensions. */
function blobs(centres: number[][], perBlob: number, d: number, sigma: number, seed: number) {
  const rng = mulberry32(seed);
  const x = new Float64Array(centres.length * perBlob * d);
  const labels: number[] = [];
  centres.forEach((c, b) => {
    for (let i = 0; i < perBlob; i++) {
      const row = labels.length;
      labels.push(b);
      for (let j = 0; j < d; j++) x[row * d + j] = c[j % c.length] + sigma * gaussian(rng);
    }
  });
  return { x, labels, n: labels.length };
}

describe('seeded random numbers', () => {
  it('give the same stream for the same seed and a different one for another seed', () => {
    const a = mulberry32(7);
    const b = mulberry32(7);
    const c = mulberry32(8);
    const sa = Array.from({ length: 5 }, a);
    expect(Array.from({ length: 5 }, b)).toEqual(sa);
    expect(Array.from({ length: 5 }, c)).not.toEqual(sa);
    expect(sa.every((v) => v >= 0 && v < 1)).toBe(true);
  });
});

describe('PCA', () => {
  it('matches scikit-learn on the real Iris data: ratios 0.9246, 0.0531, 0.0171, 0.0052', () => {
    const iris = load('iris.json');
    const r = pca(iris.vectors, iris.n, iris.d, 4);
    const reference = [0.924619, 0.053066, 0.017103, 0.005212];
    reference.forEach((v, i) => expect(r.explained[i]).toBeCloseTo(v, 4));
    expect(r.explained.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 6);
  });

  it('finds the known first Iris axis (up to sign)', () => {
    const iris = load('iris.json');
    const pc1 = pca(iris.vectors, iris.n, iris.d, 1).components[0];
    [0.361387, 0.084523, 0.856671, 0.358289].forEach((v, j) => expect(Math.abs(pc1[j])).toBeCloseTo(v, 4));
  });

  it('puts all variance on PC1 for points on the line y = 2x', () => {
    const pts = Array.from({ length: 20 }, (_, i) => [i - 9.5, 2 * (i - 9.5)]);
    const r = pca(pts.flat(), 20, 2, 2);
    expect(r.explained[0]).toBeGreaterThan(0.999999);
    expect(r.explained[1]).toBeLessThan(1e-9);
    expect(r.components[0][0]).toBeCloseTo(1 / Math.sqrt(5), 6);
    expect(r.components[0][1]).toBeCloseTo(2 / Math.sqrt(5), 6);
  });

  it('matches scikit-learn on the real digits data', () => {
    const digits = load('digits.json');
    const r = pca(digits.vectors, digits.n, digits.d, 5);
    [0.148906, 0.136188, 0.117946, 0.0841, 0.057824].forEach((v, i) => expect(r.explained[i]).toBeCloseTo(v, 4));
  });

  it('returns orthonormal components whose scores have the stated variance', () => {
    const { x, n } = blobs([[0, 0, 0, 0, 0], [3, 1, 0, 2, 5]], 30, 5, 1, 3);
    const r = pca(x, n, 5, 3);
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b <= a; b++) {
        const dot = r.components[a].reduce((s, v, j) => s + v * r.components[b][j], 0);
        expect(dot).toBeCloseTo(a === b ? 1 : 0, 6);
      }
      let sum = 0;
      for (let i = 0; i < n; i++) sum += r.scores[i * 3 + a] ** 2;
      expect(sum / (n - 1)).toBeCloseTo(r.eigenvalues[a], 6);
    }
    expect(r.eigenvalues[0]).toBeGreaterThanOrEqual(r.eigenvalues[1]);
    expect(r.eigenvalues[1]).toBeGreaterThanOrEqual(r.eigenvalues[2]);
  });

  it('is deterministic and clamps k to the number of dimensions', () => {
    const { x, n } = blobs([[0, 0], [4, 4]], 10, 2, 1, 5);
    const a = pca(x, n, 2, 9);
    const b = pca(x, n, 2, 9);
    expect(a.k).toBe(2);
    expect(Array.from(a.scores)).toEqual(Array.from(b.scores));
  });

  it('handles wide data (more than 256 dimensions) through the implicit covariance path', () => {
    const rng = mulberry32(11);
    const n = 50;
    const d = 300;
    const u = Array.from({ length: d }, () => gaussian(rng));
    const v = Array.from({ length: d }, () => gaussian(rng));
    const x = new Float64Array(n * d);
    for (let i = 0; i < n; i++) {
      const a = 5 * gaussian(rng);
      const b = 2 * gaussian(rng);
      for (let j = 0; j < d; j++) x[i * d + j] = a * u[j] + b * v[j];
    }
    const r = pca(x, n, d, 3);
    expect(r.explained[0] + r.explained[1]).toBeGreaterThan(0.999999);
    expect(r.explained[2]).toBeLessThan(1e-9);
  });
});

describe('nearest neighbours', () => {
  const pts = [1, 0, 10, 0, 0.9, 0.5, 0, 3];

  it('Euclidean and cosine can disagree', () => {
    const euclid = nearestNeighbours(pts, 4, 2, 0, 3, 'euclidean');
    const cosine = nearestNeighbours(pts, 4, 2, 0, 3, 'cosine');
    expect(euclid.map((n) => n.index)).toEqual([2, 3, 1]);
    expect(cosine.map((n) => n.index)).toEqual([1, 2, 3]);
    expect(cosine[0].distance).toBeCloseTo(0, 12);
  });

  it('excludes the point itself, sorts nearest first and clamps k', () => {
    const r = nearestNeighbours(pts, 4, 2, 2, 10, 'euclidean');
    expect(r).toHaveLength(3);
    expect(r.every((n) => n.index !== 2)).toBe(true);
    for (let i = 1; i < r.length; i++) expect(r[i].distance).toBeGreaterThanOrEqual(r[i - 1].distance);
  });

  it('finds animals near "dog" in the real word vectors', () => {
    const words = load('words.json');
    const labels = words.columns[words.labelColumn].values;
    const cats = words.columns[words.columns.findIndex((c) => c.name === 'category')].values;
    const dog = labels.indexOf('dog');
    const near = nearestNeighbours(words.vectors, words.n, words.d, dog, 10, 'cosine');
    const animals = near.filter((n) => cats[n.index] === 'animals').length;
    expect(animals).toBeGreaterThanOrEqual(6);
  });
});

describe('t-SNE', () => {
  const centres = [Array(10).fill(0), Array(10).fill(8)];

  it('keeps two well-separated Gaussian blobs apart: kNN accuracy above 0.95', () => {
    const { x, labels, n } = blobs(centres, 40, 10, 1, 21);
    const t = new Tsne(x, n, 10, { perplexity: 15, seed: 4, learningRate: 50 });
    t.run(500);
    expect(knnAccuracy(t.y, n, 2, labels, 5)).toBeGreaterThan(0.95);
  });

  it('separates three blobs too', () => {
    const { x, labels, n } = blobs([Array(8).fill(0), Array(8).fill(7), [0, 7, 0, 7, 0, 7, 0, 7]], 30, 8, 1, 2);
    const t = new Tsne(x, n, 8, { perplexity: 12, seed: 1, learningRate: 50 });
    t.run(500);
    expect(knnAccuracy(t.y, n, 2, labels, 5)).toBeGreaterThan(0.95);
  });

  it('gives the same layout for the same seed, and another for a different seed', () => {
    const { x, n } = blobs(centres, 15, 10, 1, 9);
    const run = (seed: number) => {
      const t = new Tsne(x, n, 10, { perplexity: 8, seed });
      t.run(40);
      return Array.from(t.y);
    };
    expect(run(3)).toEqual(run(3));
    expect(run(3)).not.toEqual(run(4));
  });

  it('builds affinities that sum to 1 and a finite KL divergence', () => {
    const { x, n } = blobs(centres, 15, 10, 1, 9);
    const t = new Tsne(x, n, 10, { perplexity: 8 });
    t.run(20);
    expect(t.affinitySum()).toBeCloseTo(1, 9);
    const kl = t.klDivergence();
    expect(Number.isFinite(kl)).toBe(true);
    expect(kl).toBeGreaterThan(0);
  });

  it('limits perplexity when there are few points', () => {
    const { x, n } = blobs(centres, 5, 10, 1, 9);
    const t = new Tsne(x, n, 10, { perplexity: 30 });
    expect(t.perplexity).toBeCloseTo((n - 1) / 3, 9);
  });

  it('refuses fewer than 3 points', () => {
    expect(() => new Tsne([0, 0, 1, 1], 2, 2)).toThrow();
  });

  it('works in slices: preparation first, then iterations, never stalling', () => {
    const { x, n } = blobs(centres, 20, 10, 1, 9);
    const t = new Tsne(x, n, 10, { perplexity: 8 });
    let clock = 0;
    const now = () => (clock += 1); // every call costs 1 ms
    let slices = 0;
    let first = -1;
    while (!t.ready) {
      const ran = t.advance(5, Infinity, now);
      if (first < 0) first = ran;
      slices++;
    }
    expect(first).toBe(0); // the first slice only prepares: it stops after about 5 ms
    expect(slices).toBeGreaterThan(1);
    expect(t.progress).toBe(1);
    expect(t.iter).toBeGreaterThanOrEqual(1); // the slice that finished preparing also ran an iteration
    const before = t.iter;
    expect(t.advance(5, Infinity, now)).toBeGreaterThanOrEqual(1);
    expect(t.iter).toBeGreaterThan(before);
  });

  it('survives identical points and a constant dimension without NaN', () => {
    const x = Float64Array.from([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 5, 5]);
    const t = new Tsne(x, 9, 2, { perplexity: 2 });
    t.run(30);
    expect(Array.from(t.y).every(Number.isFinite)).toBe(true);
  });

  it('keeps digit classes together on a 400-image slice of the real digits data', () => {
    const digits = load('digits.json');
    const n = 400;
    const x = digits.vectors.slice(0, n * digits.d);
    const labels = Array.from(categoriesOf(digits.columns[digits.labelColumn].values.slice(0, n))!.index);
    const t = new Tsne(x, n, digits.d, { perplexity: 30, seed: 1, learningRate: 50 });
    t.run(500);
    expect(knnAccuracy(t.y, n, 2, labels, 5)).toBeGreaterThan(0.9);
  }, 30_000);
});

describe('shipped data files', () => {
  it('Iris: 150 flowers, 4 measurements, 3 species of 50', () => {
    const iris = load('iris.json');
    expect([iris.n, iris.d]).toEqual([150, 4]);
    expect(Array.from(iris.vectors.slice(0, 4))).toEqual([5.1, 3.5, 1.4, 0.2]);
    const species = categoriesOf(iris.columns[0].values)!;
    expect(species.names).toEqual(['setosa', 'versicolor', 'virginica']);
    expect([0, 1, 2].map((c) => Array.from(species.index).filter((i) => i === c).length)).toEqual([50, 50, 50]);
  });

  it('Digits: 1797 images of 8 x 8 pixels with values 0 to 16 and the right first and last digit', () => {
    const digits = load('digits.json');
    expect([digits.n, digits.d]).toEqual([1797, 64]);
    expect(digits.image).toEqual({ width: 8, height: 8, max: 16 });
    expect(Math.min(...digits.vectors)).toBe(0);
    expect(Math.max(...digits.vectors)).toBe(16);
    const labels = digits.columns[digits.labelColumn].values;
    expect(labels[0]).toBe('0');
    expect(Array.from(digits.vectors.slice(0, 16))).toEqual([0, 0, 5, 13, 9, 1, 0, 0, 0, 0, 13, 15, 10, 15, 5, 0]);
    expect(labels[1796]).toBe('8');
    expect(Array.from(digits.vectors.slice(1796 * 64, 1796 * 64 + 8))).toEqual([0, 0, 10, 14, 8, 1, 0, 0]);
    expect(labels.filter((l) => l === '5')).toHaveLength(182);
  });

  it('Words: 500 to 800 distinct words in 8 to 12 groups, from a real model', () => {
    const raw = JSON.parse(read('words.json'));
    const words = decodeDataset(raw);
    expect(words.n).toBeGreaterThanOrEqual(500);
    expect(words.n).toBeLessThanOrEqual(800);
    expect(words.d).toBeLessThanOrEqual(256);
    const labels = words.columns[words.labelColumn].values;
    expect(new Set(labels).size).toBe(words.n);
    const cats = categoriesOf(words.columns.find((c) => c.name === 'category')!.values)!;
    expect(cats.names.length).toBeGreaterThanOrEqual(8);
    expect(cats.names.length).toBeLessThanOrEqual(12);
    expect(raw.model).toBe('minishlab/potion-base-8M');
    expect(raw.license).toBe('MIT');
    expect(words.vectors.every(Number.isFinite)).toBe(true);
  });

  it('ship in at most 1.5 MB after gzip', async () => {
    const sizes = await Promise.all(['iris.json', 'digits.json', 'words.json'].map((f) => gzipSize(read(f))));
    expect(sizes.reduce((a, b) => a + b, 0)).toBeLessThan(1.5 * 1024 * 1024);
  });
});
