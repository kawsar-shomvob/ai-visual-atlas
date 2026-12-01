// Lazy loader for the four real OpenAI encodings in the `gpt-tokenizer` package.
// Each encoding is a separate dynamic import(), so the browser only downloads the
// ones the reader asks for. Loaded encoders are cached for the life of the page.
// No DOM access: this module also runs in Node (the tests use it).

export type EncodingId = 'o200k_base' | 'cl100k_base' | 'p50k_base' | 'r50k_base';

export interface EncodingInfo {
  id: EncodingId;
  /** Models that use this encoding, as shown in the selector. */
  models: string;
  /** Rough size of the downloaded chunk, uncompressed. Shown on the load button. */
  approxMB: number;
}

export const ENCODINGS: readonly EncodingInfo[] = [
  { id: 'o200k_base', models: 'GPT-4o', approxMB: 2.4 },
  { id: 'cl100k_base', models: 'GPT-4 and GPT-3.5', approxMB: 1.2 },
  { id: 'p50k_base', models: 'Codex', approxMB: 0.6 },
  { id: 'r50k_base', models: 'GPT-2 era', approxMB: 0.6 },
];

export const DEFAULT_ENCODING: EncodingId = 'o200k_base';

export const encodingInfo = (id: EncodingId): EncodingInfo => {
  const found = ENCODINGS.find((e) => e.id === id);
  if (!found) throw new Error(`Unknown encoding: ${id}`);
  return found;
};

export interface Encoder {
  id: EncodingId;
  /** Number of ordinary tokens plus special tokens in the vocabulary. */
  vocabSize: number;
  /** Encodes text. Special-token strings such as <|endoftext|> are treated as ordinary text. */
  encode(text: string): number[];
  decode(ids: readonly number[]): string;
  /** Raw UTF-8 bytes of one token. Empty for special-token ids, which never appear in output. */
  tokenBytes(id: number): Uint8Array;
}

interface RawEncoding {
  encode(text: string, options?: { disallowedSpecial?: Set<string> | 'all' }): number[];
  decode(ids: Iterable<number>): string;
  vocabularySize: number;
}
type RawRanks = readonly (string | number[])[];

const imports: Record<EncodingId, () => Promise<[RawEncoding, RawRanks]>> = {
  o200k_base: async () => {
    const [enc, ranks] = await Promise.all([
      import('gpt-tokenizer/encoding/o200k_base'),
      import('gpt-tokenizer/bpeRanks/o200k_base'),
    ]);
    return [enc as RawEncoding, ranks.default];
  },
  cl100k_base: async () => {
    const [enc, ranks] = await Promise.all([
      import('gpt-tokenizer/encoding/cl100k_base'),
      import('gpt-tokenizer/bpeRanks/cl100k_base'),
    ]);
    return [enc as RawEncoding, ranks.default];
  },
  p50k_base: async () => {
    const [enc, ranks] = await Promise.all([
      import('gpt-tokenizer/encoding/p50k_base'),
      import('gpt-tokenizer/bpeRanks/p50k_base'),
    ]);
    return [enc as RawEncoding, ranks.default];
  },
  r50k_base: async () => {
    const [enc, ranks] = await Promise.all([
      import('gpt-tokenizer/encoding/r50k_base'),
      import('gpt-tokenizer/bpeRanks/r50k_base'),
    ]);
    return [enc as RawEncoding, ranks.default];
  },
};

// An empty set switches off the "disallowed special token" error, so the string
// "<|endoftext|>" is split like any other text.
const PLAIN_TEXT = { disallowedSpecial: new Set<string>() };
const utf8 = new TextEncoder();

function makeEncoder(id: EncodingId, enc: RawEncoding, ranks: RawRanks): Encoder {
  const byteCache = new Map<number, Uint8Array>();
  return {
    id,
    vocabSize: enc.vocabularySize,
    encode: (text) => enc.encode(text, PLAIN_TEXT),
    decode: (ids) => enc.decode(ids),
    tokenBytes(tokenId) {
      let bytes = byteCache.get(tokenId);
      if (!bytes) {
        const raw = ranks[tokenId];
        bytes = raw === undefined ? new Uint8Array(0) : typeof raw === 'string' ? utf8.encode(raw) : Uint8Array.from(raw);
        byteCache.set(tokenId, bytes);
      }
      return bytes;
    },
  };
}

const pending = new Map<EncodingId, Promise<Encoder>>();
const ready = new Map<EncodingId, Encoder>();

/** Loads an encoding once. Later calls return the cached encoder. A failed load can be retried. */
export function loadEncoder(id: EncodingId): Promise<Encoder> {
  let promise = pending.get(id);
  if (!promise) {
    promise = imports[id]().then(([enc, ranks]) => {
      const encoder = makeEncoder(id, enc, ranks);
      ready.set(id, encoder);
      return encoder;
    });
    promise.catch(() => pending.delete(id));
    pending.set(id, promise);
  }
  return promise;
}

/** The encoder if it has already loaded, otherwise undefined. Never starts a download. */
export const getLoadedEncoder = (id: EncodingId): Encoder | undefined => ready.get(id);
