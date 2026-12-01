import type { Resource } from '../types';
import { sources } from '../sources';
import { partA } from './a';
import { partB } from './b';
import { modular } from './modular';

/** Every resource, in source order (plate 1 to 16). */
const bySource = new Map<string, Resource[]>();
for (const r of [...partA, ...partB, ...modular]) {
  const list = bySource.get(r.source) ?? [];
  list.push(r);
  bySource.set(r.source, list);
}
export const resources: Resource[] = sources.flatMap((s) => bySource.get(s.slug) ?? []);

export const resourceById = new Map(resources.map((r) => [r.id, r]));
export const resourcesOf = (slug: string) => bySource.get(slug) ?? [];

/** Guard rails that run at build time. A bad entry fails the build instead of shipping. */
const seen = new Set<string>();
const slugs = new Set(sources.map((s) => s.slug));
for (const r of resources) {
  if (seen.has(r.id)) throw new Error(`Duplicate resource id: ${r.id}`);
  seen.add(r.id);
  if (!slugs.has(r.source)) throw new Error(`Unknown source in ${r.id}: ${r.source}`);
  if (!/^https?:\/\//.test(r.url)) throw new Error(`Bad URL in ${r.id}: ${r.url}`);
  if (!r.summary.trim()) throw new Error(`Missing summary in ${r.id}`);
}
for (const s of sources) {
  if (!bySource.has(s.slug)) throw new Error(`Source has no resources: ${s.slug}`);
}
