import { describe, expect, it } from 'vitest';
import {
  BYTE_VOCAB,
  bestPair,
  buildVocab,
  bytesPerToken,
  countPairs,
  decodeBpe,
  encodeBpe,
  mergePair,
  tokenLabel,
  trainBpe,
  utf8Bytes,
} from './bpe';

const a = 97;
const b = 98;
const c = 99;
const d = 100;

describe('the classic example aaabdaaabac', () => {
  const model = trainBpe('aaabdaaabac', 10);

  it('learns (a,a) then (a,b) then (Z,Y), where Z=256 and Y=257', () => {
    expect(model.merges.map((m) => [m.a, m.b, m.id])).toEqual([
      [a, a, 256],
      [a, b, 257],
      [256, 257, 258],
    ]);
  });

  it('counts the merged pairs as 4, 2 and 2', () => {
    expect(model.merges.map((m) => m.count)).toEqual([4, 2, 2]);
  });

  it('has a sequence of length 5 after 3 merges', () => {
    expect(model.seqs[3]).toEqual([258, d, 258, a, c]);
    expect(model.seqs[3]).toHaveLength(5);
  });

  it('shows the intermediate sequences', () => {
    expect(model.seqs[0]).toHaveLength(11);
    expect(model.seqs[1]).toEqual([256, a, b, d, 256, a, b, a, c]);
    expect(model.seqs[2]).toEqual([256, 257, d, 256, 257, a, c]);
  });

  it('stops after 3 merges because no pair repeats', () => {
    expect(model.merges).toHaveLength(3);
    expect(model.stoppedBecause).toBe('no-repeats');
  });

  it('keeps going on single occurrences when minCount is 1', () => {
    const greedy = trainBpe('aaabdaaabac', 10, { minCount: 1 });
    expect(greedy.merges.length).toBeGreaterThan(3);
    expect(greedy.seqs.at(-1)!.length).toBeLessThan(5);
  });

  it('stops at the limit when asked for fewer merges', () => {
    const two = trainBpe('aaabdaaabac', 2);
    expect(two.merges).toHaveLength(2);
    expect(two.stoppedBecause).toBe('limit');
  });
});

describe('pair counting', () => {
  it('sorts by count, then by smallest first id, then smallest second id', () => {
    const pairs = countPairs([3, 4, 1, 2, 1, 2, 3, 4, 0, 9]);
    expect(pairs[0]).toEqual({ a: 1, b: 2, count: 2 });
    expect(pairs[1]).toEqual({ a: 3, b: 4, count: 2 });
    expect(pairs.slice(2).every((p) => p.count === 1)).toBe(true);
    expect(pairs[2]).toEqual({ a: 0, b: 9, count: 1 });
  });

  it('breaks a tie between (a,b) and (Z,a) in favour of the smaller ids', () => {
    // After merging aa: Z a b d Z a b a c has (Z,a)=2 and (a,b)=2.
    const best = bestPair([256, a, b, d, 256, a, b, a, c]);
    expect(best).toEqual({ a, b, count: 2 });
  });

  it('counts overlapping positions, as real BPE trainers do', () => {
    expect(countPairs([a, a, a])[0]).toEqual({ a, b: a, count: 2 });
  });

  it('returns null when nothing repeats at minCount 2', () => {
    expect(bestPair([1, 2, 3, 4])).toBeNull();
    expect(bestPair([1, 2, 3, 4], 1)).toEqual({ a: 1, b: 2, count: 1 });
    expect(bestPair([])).toBeNull();
  });
});

describe('merging', () => {
  it('does not overlap: a run of 3 gives one merge, a run of 4 gives two', () => {
    expect(mergePair([1, 1, 1], 1, 1, 9)).toEqual([9, 1]);
    expect(mergePair([1, 1, 1, 1], 1, 1, 9)).toEqual([9, 9]);
  });
  it('leaves a sequence without the pair alone', () => {
    expect(mergePair([1, 2, 3], 3, 1, 9)).toEqual([1, 2, 3]);
  });
});

describe('the default corpus', () => {
  const corpus = 'low lower lowest newer wider newest widest';
  const model = trainBpe(corpus, 20);

  it('starts from bytes: ids 0-255 from UTF-8', () => {
    expect(model.seqs[0]).toEqual(utf8Bytes(corpus));
    expect(model.seqs[0].every((x) => x < BYTE_VOCAB)).toBe(true);
  });

  it('first merges (w,e), which occurs 4 times', () => {
    expect(model.merges[0]).toEqual({ a: 119, b: 101, count: 4, id: 256 });
  });

  it('shortens the sequence on every step', () => {
    for (let k = 1; k < model.seqs.length; k++) expect(model.seqs[k].length).toBeLessThan(model.seqs[k - 1].length);
  });

  it('raises bytes per token on every step', () => {
    const bytes = model.seqs[0].length;
    const ratios = model.seqs.map((s) => bytesPerToken(bytes, s.length));
    expect(ratios[0]).toBe(1);
    for (let k = 1; k < ratios.length; k++) expect(ratios[k]).toBeGreaterThan(ratios[k - 1]);
  });

  it('is deterministic', () => {
    expect(trainBpe(corpus, 20)).toEqual(model);
  });

  it('encoding the corpus with the learned merges reproduces the training sequence', () => {
    expect(encodeBpe(corpus, model.merges)).toEqual(model.seqs.at(-1));
  });

  it('decoding gives the text back', () => {
    expect(decodeBpe(model.seqs.at(-1)!, model.merges)).toBe(corpus);
  });

  it('encodes unseen text with the same merges and still decodes to it', () => {
    const ids = encodeBpe('slowest newer', model.merges);
    expect(ids.length).toBeLessThan('slowest newer'.length);
    expect(decodeBpe(ids, model.merges)).toBe('slowest newer');
  });
});

describe('vocabulary and bytes', () => {
  it('each merged id expands to the bytes of its parts', () => {
    const { merges } = trainBpe('aaabdaaabac', 3);
    const vocab = buildVocab(merges);
    expect(vocab[256]).toEqual([a, a]);
    expect(vocab[257]).toEqual([a, b]);
    expect(vocab[258]).toEqual([a, a, a, b]);
    expect(vocab).toHaveLength(BYTE_VOCAB + 3);
  });

  it('works on bytes, so one non-ASCII character is several ids', () => {
    expect(utf8Bytes('é')).toEqual([0xc3, 0xa9]);
    expect(utf8Bytes('🚀')).toHaveLength(4);
  });

  it('round-trips non-ASCII text through training, encoding and decoding', () => {
    const corpus = 'héllo héllo wörld wörld 你好 你好';
    const { merges } = trainBpe(corpus, 30);
    expect(decodeBpe(encodeBpe(corpus, merges), merges)).toBe(corpus);
  });

  it('labels a stray byte as hex and a whole character as text', () => {
    expect(tokenLabel([0xc3])).toBe('\\xc3');
    expect(tokenLabel([0xc3, 0xa9])).toBe('é');
    expect(tokenLabel([108, 111])).toBe('lo');
  });

  it('handles empty and one-byte corpora', () => {
    expect(trainBpe('', 5)).toMatchObject({ merges: [], stoppedBecause: 'too-short' });
    expect(trainBpe('a', 5).merges).toEqual([]);
    expect(encodeBpe('', [])).toEqual([]);
  });
});
