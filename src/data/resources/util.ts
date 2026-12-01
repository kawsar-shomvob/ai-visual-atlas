import type { FormatId, Part, Resource, TopicId } from '../types';

export type Row = {
  slug: string;
  title: string;
  url: string;
  format: FormatId;
  topics: TopicId[];
  level: 1 | 2 | 3;
  summary: string;
  minutes?: number;
  youtube?: string;
  group?: string;
  parts?: Part[];
};

/** Turn rows into resources for one source. The id is `<source>:<slug>`. */
export const res = (source: string, rows: Row[]): Resource[] =>
  rows.map((r) => ({ ...r, id: `${source}:${r.slug}`, source }));

/** Reading time from a page word count. Removes about 170 words of page chrome. 220 words per minute. */
export const readMinutes = (words: number): number | undefined =>
  words < 700 ? undefined : Math.max(1, Math.round((words - 170) / 220));
