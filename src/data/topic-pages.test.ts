import { describe, expect, it } from 'vitest';
import { GET } from '../pages/search-index.json';
import { url } from '../lib/url';
import { resources } from './resources';
import { topicIds, topics } from './topics';
import { topicPages } from './topic-pages';

describe('topic pages', () => {
  it('uses a URL-safe slug for every topic, because the topic id is the URL', () => {
    for (const id of topicIds) expect(id, id).toMatch(/^[a-z0-9]+(?:-[a-z0-9]+)*$/);
  });

  it('has one page for each topic, in topic order, and no page is empty', () => {
    expect(topicPages.map((p) => p.id)).toEqual(topicIds);
    for (const p of topicPages) expect(p.resources.length, p.id).toBeGreaterThan(0);
  });

  it('shows each resource on the page of every topic it has, and on no other page', () => {
    const shown = topicPages.reduce((n, p) => n + p.resources.length, 0);
    expect(shown).toBe(resources.reduce((n, r) => n + r.topics.length, 0));
    for (const p of topicPages) for (const r of p.resources) expect(r.topics, `${r.id} on ${p.id}`).toContain(p.id);
  });

  it('files every resource of a page under exactly one source, and the level counts add up', () => {
    for (const p of topicPages) {
      expect(p.sources.reduce((n, s) => n + s.items.length, 0), `${p.id} sources`).toBe(p.resources.length);
      expect(p.sources.reduce((n, s) => n + s.groups.reduce((m, g) => m + g.items.length, 0), 0), `${p.id} groups`).toBe(p.resources.length);
      expect(p.levels[0] + p.levels[1] + p.levels[2], `${p.id} levels`).toBe(p.resources.length);
    }
  });

  it('finds at least one way in for every topic that has no lab: a path or a source', () => {
    for (const p of topicPages) expect(p.labs.length + p.paths.length + p.sources.length, p.id).toBeGreaterThan(0);
  });
});

describe('search index', () => {
  it('lists every topic, in topic order, with a link to its own page', async () => {
    const res = await GET({} as never);
    const items = (await res.json()) as { k: string; t: string; u: string; e: 0 | 1 }[];
    const found = items.filter((i) => i.k === 'topic');
    expect(found.map((i) => i.u)).toEqual(topicIds.map((id) => url(`/topics/${id}/`)));
    expect(found.map((i) => i.t)).toEqual(topicIds.map((id) => topics[id].label));
    for (const i of found) expect(i.e, i.u).toBe(0);
  });
});
