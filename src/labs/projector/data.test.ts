import { describe, expect, it } from 'vitest';
import { DataError, MAX_POINTS, buildCustomDataset, categoriesOf, parseMetadata, parseVectors, styleOfCategory } from './data';

const message = (fn: () => unknown): string => {
  try {
    fn();
  } catch (e) {
    expect(e).toBeInstanceOf(DataError);
    return (e as Error).message;
  }
  throw new Error('expected a DataError');
};

describe('parseVectors', () => {
  it('reads tab-separated rows', () => {
    const r = parseVectors('1\t2\t3\n4\t5\t6\n7\t8\t9\n');
    expect([r.n, r.d]).toEqual([3, 3]);
    expect(Array.from(r.vectors)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  });

  it('also accepts commas or spaces, CRLF line ends and a byte order mark', () => {
    expect(Array.from(parseVectors('\uFEFF1,2\r\n3,4\r\n5,6\r\n').vectors)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(Array.from(parseVectors('1 2\n3  4\n5 6').vectors)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('reads decimals, negatives and exponents', () => {
    expect(Array.from(parseVectors('-1.5\t2e-3\n0.25\t1e2\n3\t4').vectors.slice(0, 4))).toEqual([-1.5, 0.002, 0.25, 100]);
  });

  it('says what is wrong, with line and column', () => {
    expect(message(() => parseVectors(''))).toMatch(/empty/);
    expect(message(() => parseVectors('1\t2\n3\t4'))).toMatch(/at least 3/);
    expect(message(() => parseVectors('1\t2\n3\t4\n5'))).toBe('Line 3 has 1 value, but line 1 has 2. Every line needs the same number of values.');
    expect(message(() => parseVectors('1\t2\n3\tabc\n5\t6'))).toBe('Line 2, column 2: “abc” is not a number.');
    expect(message(() => parseVectors('1\t\n3\t4\n5\t6'))).toBe('Line 1, column 2: the value is empty.');
    expect(message(() => parseVectors('1\t2\n\n5\t6\n7\t8'))).toMatch(/Line 2 is empty/);
  });

  it('points out a header row', () => {
    expect(message(() => parseVectors('x\ty\n1\t2\n3\t4'))).toMatch(/no header row/);
  });

  it('rejects NaN, Infinity and too many points', () => {
    expect(message(() => parseVectors('1\tNaN\n2\t3\n4\t5'))).toMatch(/not a number/);
    expect(message(() => parseVectors('1\tInfinity\n2\t3\n4\t5'))).toMatch(/not a number/);
    const big = Array.from({ length: MAX_POINTS + 1 }, () => '1\t2').join('\n');
    expect(message(() => parseVectors(big))).toMatch(/up to 2,000/);
  });
});

describe('parseMetadata', () => {
  it('one column: no header, one label per point', () => {
    const cols = parseMetadata('cat\ndog\nbird\n', 3);
    expect(cols).toEqual([{ name: 'label', values: ['cat', 'dog', 'bird'] }]);
  });

  it('several columns: the first line is the header and the first column is the label', () => {
    const cols = parseMetadata('word\tgroup\ncat\tanimal\ndog\tanimal\nred\tcolour\n', 3);
    expect(cols.map((c) => c.name)).toEqual(['word', 'group']);
    expect(cols[1].values).toEqual(['animal', 'animal', 'colour']);
  });

  it('is empty for an empty box', () => {
    expect(parseMetadata('  \n', 3)).toEqual([]);
  });

  it('explains a count mismatch for either shape', () => {
    expect(message(() => parseMetadata('a\nb', 3))).toMatch(/2 lines but there are 3 points/);
    expect(message(() => parseMetadata('w\tg\na\tb\nc\td', 3))).toMatch(/header and 2 rows/);
  });

  it('explains a ragged row', () => {
    expect(message(() => parseMetadata('w\tg\na\tb\nc\nd\te', 3))).toBe('Metadata line 3 has 1 column, but the header has 2.');
  });
});

describe('buildCustomDataset', () => {
  it('builds a data set with labels and picks a categorical column to colour by', () => {
    const ds = buildCustomDataset('1\t2\n3\t4\n5\t6\n7\t8', 'name\tgroup\na\tx\nb\tx\nc\ty\nd\ty');
    expect([ds.n, ds.d]).toEqual([4, 2]);
    expect(ds.columns[ds.labelColumn].values).toEqual(['a', 'b', 'c', 'd']);
    expect(ds.columns[ds.colorColumn].name).toBe('group');
  });

  it('works with no metadata: points are labelled #1, #2, ...', () => {
    const ds = buildCustomDataset('1\t2\n3\t4\n5\t6', '');
    expect(ds.columns[0].values).toEqual(['#1', '#2', '#3']);
    expect(ds.colorColumn).toBe(-1);
  });

  it('passes parse errors through', () => {
    expect(message(() => buildCustomDataset('1\t2\n3\t4\n5\tx', ''))).toMatch(/Line 3, column 2/);
  });
});

describe('categories', () => {
  it('numbers up to 18 groups, in order of first appearance', () => {
    const c = categoriesOf(['b', 'a', 'b', 'c'])!;
    expect(c.names).toEqual(['b', 'a', 'c']);
    expect(Array.from(c.index)).toEqual([0, 1, 0, 2]);
  });

  it('sorts numeric labels as numbers', () => {
    expect(categoriesOf(['10', '2', '1'])!.names).toEqual(['1', '2', '10']);
  });

  it('returns null when there are too many distinct values', () => {
    expect(categoriesOf(Array.from({ length: 30 }, (_, i) => String(i)))).toBeNull();
  });

  it('pairs 6 colours with 3 shapes, so 18 groups stay distinct', () => {
    const seen = new Set(Array.from({ length: 18 }, (_, i) => JSON.stringify(styleOfCategory(i))));
    expect(seen.size).toBe(18);
  });
});
