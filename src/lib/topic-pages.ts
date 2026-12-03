import type { FormatId, Lab, Path, Resource, Source, TopicId } from '../data/types';
import { formats } from '../data/topics';

/** The catalog pieces a topic page reads. They are passed in, so tests can use small fixtures. */
export interface Catalog {
  /** In plate order (1 to 16). */
  sources: Source[];
  /** In catalog order: by source, then by position inside the source. */
  resources: Resource[];
  labs: Lab[];
  paths: Path[];
}

/** Neighbouring items of one source that share a `group` label. `null` means no label. */
export interface TopicGroup {
  name: string | null;
  items: Resource[];
}

export interface TopicSource {
  source: Source;
  items: Resource[];
  groups: TopicGroup[];
}

export interface TopicPath {
  path: Path;
  /** How many steps of the path are on the topic. */
  steps: number;
}

export interface TopicPage {
  id: TopicId;
  resources: Resource[];
  /** Resource counts for level 1, 2 and 3. */
  levels: [number, number, number];
  /** Video length and reading time of all the resources, in minutes. */
  minutes: number;
  /** The formats in use, in the order of `formats`. */
  formats: FormatId[];
  /** The sources that have a resource on the topic, in plate order. */
  sources: TopicSource[];
  labs: Lab[];
  paths: TopicPath[];
}

/** Split a list into runs of neighbouring items with the same `group` label. */
function groupRuns(items: Resource[]): TopicGroup[] {
  const runs: TopicGroup[] = [];
  for (const r of items) {
    const name = r.group ?? null;
    const last = runs.at(-1);
    if (last && last.name === name) last.items.push(r);
    else runs.push({ name, items: [r] });
  }
  return runs;
}

/** Everything one topic page shows, taken from the catalog. */
export function buildTopicPage(id: TopicId, catalog: Catalog): TopicPage {
  const resources = catalog.resources.filter((r) => r.topics.includes(id));

  const known = new Set(catalog.sources.map((s) => s.slug));
  for (const r of resources) {
    if (!known.has(r.source)) throw new Error(`Resource ${r.id} names an unknown source: ${r.source}`);
  }

  const sources = catalog.sources.flatMap((source) => {
    const items = resources.filter((r) => r.source === source.slug);
    return items.length ? [{ source, items, groups: groupRuns(items) }] : [];
  });

  const levels: [number, number, number] = [0, 0, 0];
  for (const r of resources) levels[r.level - 1]++;

  const resourceById = new Map(catalog.resources.map((r) => [r.id, r]));
  const labBySlug = new Map(catalog.labs.map((l) => [l.slug, l]));
  const onTopic = (ref: string): boolean => {
    if (ref.startsWith('r:')) return resourceById.get(ref.slice(2))?.topics.includes(id) ?? false;
    if (ref.startsWith('l:')) return labBySlug.get(ref.slice(2))?.topics.includes(id) ?? false;
    return false;
  };

  return {
    id,
    resources,
    levels,
    minutes: resources.reduce((total, r) => total + (r.minutes ?? 0), 0),
    formats: (Object.keys(formats) as FormatId[]).filter((f) => resources.some((r) => r.format === f)),
    sources,
    labs: catalog.labs.filter((l) => l.topics.includes(id)),
    paths: catalog.paths.flatMap((path) => {
      const steps = path.steps.filter((s) => onTopic(s.ref)).length;
      return steps ? [{ path, steps }] : [];
    }),
  };
}
