// Byte-pair encoding, written from scratch (no library). No DOM: runs in Node.
//
// Start from the UTF-8 bytes of a corpus (ids 0-255). Count every adjacent pair of
// ids, merge the most frequent pair into a new id (256, 257, ...), and repeat.
// Ties go to the smallest pair of ids: compare the first id, then the second.

export interface PairCount {
  a: number;
  b: number;
  count: number;
}

export interface Merge extends PairCount {
  /** The new token id: 256 plus the merge's position in the list. */
  id: number;
}

export interface BpeModel {
  merges: Merge[];
  /** seqs[k] is the corpus as token ids after k merges. seqs[0] is the raw bytes. */
  seqs: number[][];
  /** Why training ended: it hit the requested number of merges, or no pair repeats. */
  stoppedBecause: 'limit' | 'no-repeats' | 'too-short';
}

/** Ids below this are single bytes. */
export const BYTE_VOCAB = 256;

/** A pair must occur at least this often to be worth merging. */
export const DEFAULT_MIN_COUNT = 2;

const KEY = 2 ** 24;
const utf8 = new TextEncoder();
const textDecoder = new TextDecoder('utf-8');

export const utf8Bytes = (text: string): number[] => Array.from(utf8.encode(text));

/** Every adjacent pair with its count, most frequent first, ties by smallest ids. */
export function countPairs(seq: readonly number[]): PairCount[] {
  const counts = new Map<number, number>();
  for (let i = 0; i + 1 < seq.length; i++) {
    const key = seq[i] * KEY + seq[i + 1];
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const pairs: PairCount[] = [];
  for (const [key, count] of counts) pairs.push({ a: Math.floor(key / KEY), b: key % KEY, count });
  pairs.sort((x, y) => y.count - x.count || x.a - y.a || x.b - y.b);
  return pairs;
}

/** The pair to merge next, or null when no pair occurs at least `minCount` times. */
export function bestPair(seq: readonly number[], minCount = DEFAULT_MIN_COUNT): PairCount | null {
  const top = countPairs(seq)[0];
  return top && top.count >= minCount ? top : null;
}

/** Replaces every non-overlapping (a, b), scanning left to right, with `id`. */
export function mergePair(seq: readonly number[], a: number, b: number, id: number): number[] {
  const out: number[] = [];
  let i = 0;
  while (i < seq.length) {
    if (i + 1 < seq.length && seq[i] === a && seq[i + 1] === b) {
      out.push(id);
      i += 2;
    } else {
      out.push(seq[i]);
      i += 1;
    }
  }
  return out;
}

/** Trains up to `maxMerges` merges on the corpus. Keeps the sequence after every step. */
export function trainBpe(text: string, maxMerges: number, options: { minCount?: number } = {}): BpeModel {
  const minCount = options.minCount ?? DEFAULT_MIN_COUNT;
  let seq = utf8Bytes(text);
  const seqs: number[][] = [seq];
  const merges: Merge[] = [];
  let stoppedBecause: BpeModel['stoppedBecause'] = 'limit';
  while (merges.length < maxMerges) {
    if (seq.length < 2) {
      stoppedBecause = 'too-short';
      break;
    }
    const pair = bestPair(seq, minCount);
    if (!pair) {
      stoppedBecause = 'no-repeats';
      break;
    }
    const id = BYTE_VOCAB + merges.length;
    merges.push({ ...pair, id });
    seq = mergePair(seq, pair.a, pair.b, id);
    seqs.push(seq);
  }
  return { merges, seqs, stoppedBecause };
}

/** Bytes behind every id: ids 0-255 are themselves, each merge joins its two parts. */
export function buildVocab(merges: readonly Merge[]): number[][] {
  const vocab: number[][] = Array.from({ length: BYTE_VOCAB }, (_, i) => [i]);
  for (const m of merges) vocab[m.id] = [...vocab[m.a], ...vocab[m.b]];
  return vocab;
}

/** Encodes new text with learned merges, applying them in the order they were learned. */
export function encodeBpe(text: string, merges: readonly Merge[]): number[] {
  let seq = utf8Bytes(text);
  for (const m of merges) {
    if (seq.length < 2) break;
    seq = mergePair(seq, m.a, m.b, m.id);
  }
  return seq;
}

/** Turns ids back into text. A byte that is part of a character decodes to U+FFFD on its own. */
export function decodeBpe(ids: readonly number[], merges: readonly Merge[]): string {
  const vocab = buildVocab(merges);
  const bytes = ids.flatMap((id) => vocab[id] ?? []);
  return textDecoder.decode(Uint8Array.from(bytes));
}

/** Bytes per token for a sequence that came from `byteCount` bytes. */
export const bytesPerToken = (byteCount: number, tokenCount: number): number => (tokenCount > 0 ? byteCount / tokenCount : 0);

/**
 * Readable label for a token: its text when the bytes are whole characters,
 * otherwise \xNN escapes for the stray bytes.
 */
export function tokenLabel(bytes: readonly number[]): string {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(bytes));
  } catch {
    return bytes.map((b) => (b < 0x80 ? String.fromCharCode(b) : `\\x${b.toString(16).padStart(2, '0')}`)).join('');
  }
}
