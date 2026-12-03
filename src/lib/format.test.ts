import { describe, expect, it } from 'vitest';
import { plural } from './format';

describe('plural', () => {
  it('uses the singular for exactly one', () => {
    expect(plural(1, 'lab')).toBe('1 lab');
  });
  it('adds an s for zero and for more than one', () => {
    expect(plural(0, 'lab')).toBe('0 labs');
    expect(plural(2, 'lab')).toBe('2 labs');
    expect(plural(178, 'lesson')).toBe('178 lessons');
  });
  it('takes an explicit plural when adding an s is wrong', () => {
    expect(plural(1, 'study', 'studies')).toBe('1 study');
    expect(plural(3, 'study', 'studies')).toBe('3 studies');
  });
});
