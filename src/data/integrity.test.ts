import { describe, expect, it } from 'vitest';
import { sources } from './sources';
import { labs } from './labs';
import { paths } from './paths';
import { resources, resourcesOf } from './resources';
import { topicIds } from './topics';

describe('catalog integrity', () => {
  it('has the 16 sources, numbered 1 to 16 in order', () => {
    expect(sources.map((s) => s.n)).toEqual(Array.from({ length: 16 }, (_, i) => i + 1));
    expect(new Set(sources.map((s) => s.slug)).size).toBe(16);
  });
  it('gives every source at least one resource', () => {
    for (const s of sources) expect(resourcesOf(s.slug).length, s.slug).toBeGreaterThan(0);
  });
  it('uses unique resource ids and known topics', () => {
    expect(new Set(resources.map((r) => r.id)).size).toBe(resources.length);
    for (const r of resources) for (const t of r.topics) expect(topicIds, r.id).toContain(t);
  });
  it('uses https links, except four plain-http pages that the TensorFlow Playground page itself links to', () => {
    const http = resources.filter((r) => r.url.startsWith('http://')).map((r) => r.id).sort();
    expect(http).toEqual(['tf-playground:colah-topology', 'tf-playground:convnetjs-2d', 'tf-playground:deep-learning-book', 'tf-playground:nielsen-book']);
  });
  it('gives every YouTube resource a video id and a length', () => {
    for (const r of resources.filter((x) => x.youtube)) {
      expect(r.youtube, r.id).toMatch(/^[\w-]{11}$/);
      expect(r.minutes, r.id).toBeGreaterThan(0);
    }
  });
});

describe('labs and paths', () => {
  it('has a page for every lab', () => {
    const pages = Object.keys(import.meta.glob('../pages/labs/*.astro'));
    for (const l of labs) expect(pages, `page for ${l.slug}`).toContain(`../pages/labs/${l.slug}.astro`);
  });
  it('credits only sources that exist', () => {
    const slugs = new Set(sources.map((s) => s.slug));
    for (const l of labs) for (const s of l.inspiredBy) expect(slugs.has(s), `${l.slug} -> ${s}`).toBe(true);
  });
  it('has non-empty paths whose steps resolve (checked at import time)', () => {
    expect(paths.length).toBeGreaterThanOrEqual(5);
    for (const p of paths) expect(p.steps.length, p.slug).toBeGreaterThan(2);
  });
});
