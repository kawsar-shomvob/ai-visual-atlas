import { describe, expect, it } from 'vitest';
import { url, withBase } from './url';

describe('withBase', () => {
  it('prefixes root-relative paths', () => {
    expect(withBase('/ai-visual-atlas', '/labs/tokenizer/')).toBe('/ai-visual-atlas/labs/tokenizer/');
    expect(withBase('/ai-visual-atlas', '/')).toBe('/ai-visual-atlas/');
    expect(withBase('/ai-visual-atlas', '/library/?topic=embeddings')).toBe('/ai-visual-atlas/library/?topic=embeddings');
    expect(withBase('/ai-visual-atlas', '/data/projector/iris.json')).toBe('/ai-visual-atlas/data/projector/iris.json');
  });
  it('adds a missing leading slash', () => {
    expect(withBase('/ai-visual-atlas', 'labs/')).toBe('/ai-visual-atlas/labs/');
  });
  it('leaves an empty base alone', () => {
    expect(withBase('', '/labs/')).toBe('/labs/');
    expect(withBase('', '/')).toBe('/');
  });
  it('passes external, protocol-relative, hash and query links through', () => {
    for (const p of ['https://example.com/a', 'http://example.com', '//cdn.example.com/x.js', 'mailto:a@b.c', '#section', '?q=1']) {
      expect(withBase('/ai-visual-atlas', p)).toBe(p);
    }
  });
});

describe('url (default base is "/")', () => {
  it('returns root paths unchanged under the default base', () => {
    expect(url('/labs/')).toBe('/labs/');
    expect(url('/')).toBe('/');
  });
});
