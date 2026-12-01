export type TopicId =
  | 'neural-networks'
  | 'transformers'
  | 'tokenization'
  | 'embeddings'
  | 'architecture'
  | 'inference'
  | 'interpretability'
  | 'math-stats'
  | 'classical-ml'
  | 'build-it';

export type FormatId = 'tool' | 'explorable' | 'article' | 'video' | 'handbook' | 'code' | 'paper';

export interface Source {
  /** Plate number: the position in the original list of 16. */
  n: number;
  slug: string;
  name: string;
  by: string;
  url: string;
  /** One sentence about what the site is. Original wording. */
  blurb: string;
  /** What a learner gets from it. Original wording. */
  covers: string;
  topics: TopicId[];
  /** Only set when verified from the repository or the page itself. */
  license?: { label: string; scope: string; url?: string };
  repo?: string;
  /** True when the site sends no X-Frame-Options or frame-ancestors block (checked by header scan). */
  embed: boolean;
}

export interface Part {
  title: string;
  /** Deep link into the page when the section has a verified anchor. */
  url?: string;
}

export interface Resource {
  id: string;
  source: string;
  title: string;
  url: string;
  format: FormatId;
  topics: TopicId[];
  /** One sentence, original wording. */
  summary: string;
  /** Video length, or reading time estimated at 220 words per minute. */
  minutes?: number;
  /** 1 beginner, 2 intermediate, 3 advanced. */
  level: 1 | 2 | 3;
  /** YouTube video ID when the resource is a video that allows embedding. */
  youtube?: string;
  /** Chapter or section label inside the source, for grouping. */
  group?: string;
  /** Outline of the page: sections, chapters or datasets. */
  parts?: Part[];
}

export interface Lab {
  slug: string;
  title: string;
  tagline: string;
  /** Source slugs this lab re-implements in spirit. */
  inspiredBy: string[];
  topics: TopicId[];
}

export interface Path {
  slug: string;
  title: string;
  pitch: string;
  /** Items in order. `r:` = resource id, `l:` = lab slug. */
  steps: { ref: string; note: string }[];
}
