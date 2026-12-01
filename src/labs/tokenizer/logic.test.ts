import { describe, expect, it } from 'vitest';
import { ENCODINGS, getLoadedEncoder, loadEncoder, type EncodingId } from './encodings';
import { DEFAULT_TEXT, SAMPLES } from './samples';
import {
  analyzeTokens,
  charsPerToken,
  countChars,
  describeToken,
  explainPartial,
  toHex,
  visibleWhitespace,
} from './logic';

const ids = ENCODINGS.map((e) => e.id);

describe('real encodings (gpt-tokenizer)', () => {
  it('o200k_base encodes "You are a helpful assistant" as the known ids', async () => {
    const enc = await loadEncoder('o200k_base');
    expect(enc.encode('You are a helpful assistant')).toEqual([3575, 553, 261, 10297, 29186]);
  });

  it('cl100k_base encodes "Hello world" as [9906, 1917]', async () => {
    const enc = await loadEncoder('cl100k_base');
    expect(enc.encode('Hello world')).toEqual([9906, 1917]);
  });

  it('caches loaded encoders', async () => {
    expect(getLoadedEncoder('p50k_base')).toBeUndefined();
    const a = await loadEncoder('p50k_base');
    const b = await loadEncoder('p50k_base');
    expect(b).toBe(a);
    expect(getLoadedEncoder('p50k_base')).toBe(a);
  });

  it.each(ids)('%s: decode(encode(x)) equals x for every sample and the default text', async (id) => {
    const enc = await loadEncoder(id);
    for (const text of [DEFAULT_TEXT, ...SAMPLES.map((s) => s.text), '', '\n\n', '  \t ', 'a'.repeat(500)]) {
      expect(enc.decode(enc.encode(text))).toBe(text);
    }
  });

  it.each(ids)('%s: token bytes join back to the UTF-8 of the text', async (id) => {
    const enc = await loadEncoder(id);
    const utf8 = new TextEncoder();
    for (const text of [DEFAULT_TEXT, ...SAMPLES.map((s) => s.text)]) {
      const tokens = enc.encode(text);
      const joined = tokens.flatMap((t) => Array.from(enc.tokenBytes(t)));
      expect(joined).toEqual(Array.from(utf8.encode(text)));
    }
  });

  it.each(ids)('%s: <|endoftext|> is ordinary text, not one special token', async (id) => {
    const enc = await loadEncoder(id);
    const tokens = enc.encode('<|endoftext|>');
    expect(tokens.length).toBeGreaterThan(1);
    // Special-token ids have no entry in the ordinary vocabulary, so tokenBytes is empty for them.
    expect(tokens.every((t) => enc.tokenBytes(t).length > 0)).toBe(true);
    expect(enc.decode(tokens)).toBe('<|endoftext|>');
  });

  it('the four encodings give different counts on the same text', async () => {
    const counts = new Map<EncodingId, number>();
    for (const id of ids) counts.set(id, (await loadEncoder(id)).encode('আমি বাংলায় গান গাই').length);
    expect(counts.get('o200k_base')!).toBeLessThan(counts.get('cl100k_base')!);
    expect(counts.get('cl100k_base')!).toBeLessThan(counts.get('r50k_base')!);
  });
});

describe('partial UTF-8 tokens', () => {
  it('flags tokens that cut a Bengali character in the GPT-2 era encoding', async () => {
    const enc = await loadEncoder('r50k_base');
    const tokens = enc.encode('আমি');
    const info = analyzeTokens(tokens, enc.tokenBytes);
    expect(info.some((t) => t.partial)).toBe(true);
    const cut = info.find((t) => t.partial)!;
    expect(cut.splits[0].tokens).toBeGreaterThan(1);
    expect(explainPartial(cut)).toContain('UTF-8');
    expect(describeToken(cut)).toContain('partial UTF-8');
  });

  it('does not flag whole characters', async () => {
    const enc = await loadEncoder('o200k_base');
    const info = analyzeTokens(enc.encode('You are a helpful assistant'), enc.tokenBytes);
    expect(info.every((t) => !t.partial)).toBe(true);
  });

  it('flags the pieces of a 4-byte emoji and says how many tokens share it', () => {
    // 🚀 is f0 9f 9a 80. Give it to the analyser as 3 tokens: [f0 9f], [9a], [80].
    const table: Record<number, number[]> = { 1: [0xf0, 0x9f], 2: [0x9a], 3: [0x80], 4: [0x61] };
    const info = analyzeTokens([4, 1, 2, 3, 4], (id) => Uint8Array.from(table[id]));
    expect(info.map((t) => t.partial)).toEqual([false, true, true, true, false]);
    expect(info[1].splits).toEqual([{ char: '🚀', tokens: 3 }]);
    expect(info[2].splits).toEqual([{ char: '🚀', tokens: 3 }]);
    expect(info[3].splits).toEqual([{ char: '🚀', tokens: 3 }]);
  });

  it('a token that ends one character and starts another lists both', () => {
    // 'é' = c3 a9, '€' = e2 82 ac. Tokens: [c3] [a9 e2] [82 ac]
    const table: Record<number, number[]> = { 1: [0xc3], 2: [0xa9, 0xe2], 3: [0x82, 0xac] };
    const info = analyzeTokens([1, 2, 3], (id) => Uint8Array.from(table[id]));
    expect(info[1].splits.map((s) => s.char)).toEqual(['é', '€']);
    expect(info[2].splits.map((s) => s.char)).toEqual(['€']);
  });

  it('handles empty input', () => {
    expect(analyzeTokens([], () => new Uint8Array(0))).toEqual([]);
  });
});

describe('display helpers', () => {
  it('shows whitespace as ·, ↵ and →', () => {
    expect(visibleWhitespace('a b\n\tc')).toBe('a·b↵→c');
  });
  it('formats bytes as hex', () => {
    expect(toHex(Uint8Array.from([0xe0, 0xa6, 0x86]))).toBe('e0 a6 86');
    expect(toHex(Uint8Array.from([1, 2, 3, 4]), 2)).toBe('01 02 …');
  });
  it('counts code points, not UTF-16 units', () => {
    expect(countChars('abc')).toBe(3);
    expect(countChars('🚀')).toBe(1);
    expect('🚀'.length).toBe(2);
  });
  it('characters per token is null for no tokens', () => {
    expect(charsPerToken(10, 0)).toBeNull();
    expect(charsPerToken(10, 4)).toBe(2.5);
  });
});
