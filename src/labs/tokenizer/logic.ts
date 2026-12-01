// Pure helpers for the Tokenize view. No DOM, no window: runs in Node.

export interface Split {
  /** A character whose UTF-8 bytes are cut by this token's edge. */
  char: string;
  /** How many tokens that one character is spread over. */
  tokens: number;
}

export interface TokenInfo {
  index: number;
  id: number;
  bytes: Uint8Array;
  /** Bytes decoded as UTF-8. A partial character decodes to U+FFFD. */
  text: string;
  /** True when the token holds only some of the UTF-8 bytes of a character. */
  partial: boolean;
  splits: Split[];
}

const decoder = new TextDecoder('utf-8');

/**
 * Describes each token: its bytes, decoded text, and whether it cuts a character
 * in half. Byte-level BPE works on bytes, so a character that takes 3 or 4 UTF-8
 * bytes can end up in several tokens.
 */
export function analyzeTokens(ids: readonly number[], bytesOf: (id: number) => Uint8Array): TokenInfo[] {
  const parts = ids.map(bytesOf);
  const offsets = new Int32Array(ids.length + 1);
  let total = 0;
  for (let i = 0; i < parts.length; i++) {
    offsets[i] = total;
    total += parts[i].length;
  }
  offsets[ids.length] = total;

  const all = new Uint8Array(total);
  const tokenAt = new Int32Array(total);
  for (let i = 0; i < parts.length; i++) {
    all.set(parts[i], offsets[i]);
    tokenAt.fill(i, offsets[i], offsets[i + 1]);
  }

  // A byte starts a character unless it is a continuation byte (10xxxxxx).
  const isStart = (k: number) => k >= total || (all[k] & 0xc0) !== 0x80;
  const charAround = (k: number) => {
    let start = k;
    while (start > 0 && !isStart(start)) start--;
    let end = start + 1;
    while (end < total && !isStart(end)) end++;
    return {
      start,
      char: decoder.decode(all.subarray(start, end)),
      tokens: tokenAt[end - 1] - tokenAt[start] + 1,
    };
  };

  return ids.map((id, index) => {
    const bytes = parts[index];
    const s = offsets[index];
    const e = offsets[index + 1];
    const cut: ReturnType<typeof charAround>[] = [];
    if (e > s) {
      // The token begins inside a character, or ends before a character is finished.
      if (!isStart(s)) cut.push(charAround(s));
      if (e < total && !isStart(e)) {
        const c = charAround(e - 1);
        if (!cut.some((x) => x.start === c.start)) cut.push(c);
      }
    }
    const splits = cut.map(({ char, tokens }) => ({ char, tokens }));
    return { index, id, bytes, text: decoder.decode(bytes), partial: splits.length > 0, splits };
  });
}

/** Lower-case hex of bytes, separated by spaces: "e0 a6 86". Long runs end with "…". */
export function toHex(bytes: Uint8Array, max = Infinity): string {
  const shown = bytes.length > max ? bytes.subarray(0, max) : bytes;
  const text = Array.from(shown, (b) => b.toString(16).padStart(2, '0')).join(' ');
  return bytes.length > max ? `${text} …` : text;
}

/** Makes spaces, newlines and tabs visible: · for space, ↵ for newline, → for tab. */
export function visibleWhitespace(text: string): string {
  return text.replace(/ /g, '·').replace(/\r/g, '␍').replace(/\n/g, '↵').replace(/\t/g, '→');
}

/** Number of Unicode code points. */
export function countChars(text: string): number {
  let n = 0;
  for (const _ of text) n++;
  return n;
}

/** Characters per token, or null when there are no tokens. */
export function charsPerToken(chars: number, tokens: number): number | null {
  return tokens > 0 ? chars / tokens : null;
}

/** Plain text a screen reader can say for one token. */
export function describeToken(t: TokenInfo): string {
  const base = `Token ${t.index + 1}, id ${t.id}, ${t.bytes.length} ${t.bytes.length === 1 ? 'byte' : 'bytes'}`;
  if (t.partial) return `${base}, partial UTF-8, bytes ${toHex(t.bytes, 8)}`;
  return `${base}, text "${visibleWhitespace(t.text)}"`;
}

/** One sentence that says why a token is partial. Empty when it is not. */
export function explainPartial(t: TokenInfo): string {
  if (!t.partial) return '';
  const list = t.splits.map((s) => `“${s.char}” (spread over ${s.tokens} tokens)`).join(' and ');
  return `Holds only some of the UTF-8 bytes of ${list}.`;
}
