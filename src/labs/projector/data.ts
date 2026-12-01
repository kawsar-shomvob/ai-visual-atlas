// Dataset decoding and the "Your data" parsers. Pure functions, no DOM: runs in Node.

export interface Column {
  name: string;
  values: string[];
}

export interface Dataset {
  id: string;
  title: string;
  description: string;
  /** Where the numbers come from. Shown under the plot. */
  source: string;
  license: string;
  n: number;
  d: number;
  /** n x d, row-major. */
  vectors: Float64Array;
  dimNames?: string[];
  /** Metadata columns. The label column is what the tooltip shows. */
  columns: Column[];
  labelColumn: number;
  /** Column used to colour points at first, or -1 for none. */
  colorColumn: number;
  /** Set for the digits data: each vector is a width x height grey-scale image. */
  image?: { width: number; height: number; max: number };
}

/** Largest data set the lab accepts. t-SNE is O(n^2) in the browser. */
export const MAX_POINTS = 2000;
export const MAX_DIMS = 1024;
/** A column with more distinct values than this is not offered for colouring. */
export const MAX_CATEGORIES = 18;

export class DataError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'DataError';
  }
}

// ---------- built-in data files ----------

export function decodeBase64(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

interface RawDataset {
  id: string;
  title: string;
  description: string;
  source: string;
  license: string;
  n: number;
  dims: number;
  dimNames?: string[];
  labelColumn: string;
  colorColumn?: string;
  meta: Record<string, string[]>;
  encoding: 'json' | 'u8-base64' | 'i8-base64';
  scale?: number;
  vectors: number[][] | string;
  image?: { width: number; height: number; max: number };
}

/** Turns one of the JSON files under public/data/projector into a Dataset. */
export function decodeDataset(raw: RawDataset): Dataset {
  const { n, dims: d } = raw;
  let vectors: Float64Array;
  if (raw.encoding === 'json') {
    const rows = raw.vectors as number[][];
    vectors = new Float64Array(n * d);
    rows.forEach((row, i) => vectors.set(row, i * d));
  } else {
    const bytes = decodeBase64(raw.vectors as string);
    const scale = raw.scale ?? 1;
    vectors = new Float64Array(n * d);
    if (bytes.length !== n * d) throw new DataError(`${raw.id}: expected ${n * d} values, found ${bytes.length}.`);
    if (raw.encoding === 'u8-base64') for (let i = 0; i < bytes.length; i++) vectors[i] = bytes[i] * scale;
    else for (let i = 0; i < bytes.length; i++) vectors[i] = ((bytes[i] << 24) >> 24) * scale;
  }
  const columns = Object.entries(raw.meta).map(([name, values]) => ({ name, values }));
  for (const c of columns) if (c.values.length !== n) throw new DataError(`${raw.id}: column ${c.name} has ${c.values.length} rows, expected ${n}.`);
  return {
    id: raw.id,
    title: raw.title,
    description: raw.description,
    source: raw.source,
    license: raw.license,
    n,
    d,
    vectors,
    dimNames: raw.dimNames,
    columns,
    labelColumn: Math.max(0, columns.findIndex((c) => c.name === raw.labelColumn)),
    colorColumn: columns.findIndex((c) => c.name === raw.colorColumn),
    image: raw.image,
  };
}

// ---------- "Your data" ----------

const splitCells = (line: string): string[] => {
  if (line.includes('\t')) return line.split('\t').map((c) => c.trim());
  if (line.includes(',')) return line.split(',').map((c) => c.trim());
  return line.trim().split(/\s+/);
};

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
const quote = (s: string) => `“${s.length > 24 ? `${s.slice(0, 24)}…` : s}”`;

/**
 * Parses a vectors file: one point per line, numbers separated by tabs
 * (commas or spaces also work). No header row.
 */
export function parseVectors(text: string): { vectors: Float64Array; n: number; d: number } {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/);
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  if (lines.length === 0) throw new DataError('The vectors box is empty. Paste one point per line, with numbers separated by tabs.');
  if (lines.length < 3) throw new DataError(`Found ${plural(lines.length, 'point')}. Add at least 3 lines, one per point.`);
  if (lines.length > MAX_POINTS) throw new DataError(`Found ${lines.length.toLocaleString('en-US')} points. This lab handles up to ${MAX_POINTS.toLocaleString('en-US')}.`);

  const first = splitCells(lines[0]);
  const d = first.length;
  if (d > MAX_DIMS) throw new DataError(`Found ${d.toLocaleString('en-US')} columns. This lab handles up to ${MAX_DIMS.toLocaleString('en-US')} dimensions.`);
  const vectors = new Float64Array(lines.length * d);
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].trim() === '') throw new DataError(`Line ${i + 1} is empty. Every line must hold one point.`);
    const cells = i === 0 ? first : splitCells(lines[i]);
    if (cells.length !== d) throw new DataError(`Line ${i + 1} has ${plural(cells.length, 'value')}, but line 1 has ${d}. Every line needs the same number of values.`);
    for (let j = 0; j < d; j++) {
      const value = cells[j] === '' ? NaN : Number(cells[j]);
      if (!Number.isFinite(value)) {
        const hint = i === 0 && cells[j] !== '' ? ' The vectors file has no header row.' : '';
        throw new DataError(`Line ${i + 1}, column ${j + 1}: ${cells[j] === '' ? 'the value is empty' : `${quote(cells[j])} is not a number`}.${hint}`);
      }
      vectors[i * d + j] = value;
    }
  }
  return { vectors, n: lines.length, d };
}

/**
 * Parses a metadata file for `n` points. With one column there is no header and
 * each line is the label of the matching point. With more columns the first line is
 * the header, and the first column is the label.
 */
export function parseMetadata(text: string, n: number): Column[] {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/);
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  if (lines.length === 0) return [];
  const multi = lines.some((l) => l.includes('\t'));
  if (!multi) {
    if (lines.length !== n) {
      throw new DataError(`The metadata has ${plural(lines.length, 'line')} but there are ${plural(n, 'point')}. With one column there is no header row, so the counts must match.`);
    }
    return [{ name: 'label', values: lines.map((l) => l.trim()) }];
  }
  const header = lines[0].split('\t').map((c) => c.trim());
  const rows = lines.slice(1);
  if (rows.length !== n) {
    throw new DataError(`The metadata has a header and ${plural(rows.length, 'row')}, but there are ${plural(n, 'point')}. With more than one column the first line is the header.`);
  }
  const names = header.map((h, j) => h || `column ${j + 1}`);
  const columns: Column[] = names.map((name) => ({ name, values: [] }));
  rows.forEach((row, i) => {
    const cells = row.split('\t').map((c) => c.trim());
    if (cells.length !== header.length) {
      throw new DataError(`Metadata line ${i + 2} has ${plural(cells.length, 'column')}, but the header has ${header.length}.`);
    }
    cells.forEach((cell, j) => columns[j].values.push(cell));
  });
  return columns;
}

/** Builds a Dataset from pasted vectors and optional metadata. Throws DataError with a plain message. */
export function buildCustomDataset(vectorsText: string, metadataText: string): Dataset {
  const { vectors, n, d } = parseVectors(vectorsText);
  let columns = parseMetadata(metadataText, n);
  const hasMeta = columns.length > 0;
  if (!hasMeta) columns = [{ name: 'point', values: Array.from({ length: n }, (_, i) => `#${i + 1}`) }];
  const colorColumn = hasMeta ? columns.findIndex((c, i) => (i > 0 || columns.length === 1) && categoriesOf(c.values) !== null) : -1;
  return {
    id: 'custom',
    title: 'Your data',
    description: `${n.toLocaleString('en-US')} points in ${d.toLocaleString('en-US')} dimensions.`,
    source: 'Pasted or loaded by you. It stays in your browser.',
    license: '',
    n,
    d,
    vectors,
    columns,
    labelColumn: 0,
    colorColumn,
  };
}

// ---------- categories ----------

export interface Categories {
  names: string[];
  /** Category index of each point. */
  index: Int32Array;
}

/** Groups a column into categories. Returns null when there are too many distinct values. */
export function categoriesOf(values: readonly string[], max = MAX_CATEGORIES): Categories | null {
  const seen = new Map<string, number>();
  for (const v of values) {
    if (!seen.has(v)) {
      if (seen.size >= max) return null;
      seen.set(v, seen.size);
    }
  }
  let names = [...seen.keys()];
  if (names.length > 1 && names.every((s) => /^-?\d+$/.test(s))) names = names.sort((a, b) => Number(a) - Number(b));
  const order = new Map(names.map((name, i) => [name, i]));
  const index = new Int32Array(values.length);
  values.forEach((v, i) => (index[i] = order.get(v) ?? 0));
  return { names, index };
}

/** Marker shapes used on top of the six colours, so 18 groups stay apart. */
export const SHAPES = ['circle', 'square', 'triangle'] as const;
export type Shape = (typeof SHAPES)[number];
export const PALETTE_SIZE = 6;

export const styleOfCategory = (i: number): { colour: number; shape: Shape } => ({
  colour: i % PALETTE_SIZE,
  shape: SHAPES[Math.floor(i / PALETTE_SIZE) % SHAPES.length],
});
