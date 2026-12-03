import { describe, expect, it } from 'vitest';
import type { Lab, Path, Resource, Source, TopicId } from '../data/types';
import { buildTopicPage, type Catalog } from './topic-pages';

const source = (n: number, slug: string): Source => ({
  n,
  slug,
  name: `Source ${slug}`,
  by: 'Someone',
  url: `https://${slug}.example/`,
  blurb: 'A blurb.',
  covers: 'Things.',
  topics: [],
  embed: false,
});

const resource = (id: string, src: string, topics: TopicId[], extra: Partial<Resource> = {}): Resource => ({
  id: `${src}:${id}`,
  source: src,
  title: id,
  url: `https://${src}.example/${id}`,
  format: 'article',
  topics,
  summary: 'A summary.',
  level: 2,
  ...extra,
});

const lab = (slug: string, topics: TopicId[]): Lab => ({ slug, title: slug, tagline: 'A tagline.', inspiredBy: [], topics });
const path = (slug: string, refs: string[]): Path => ({ slug, title: slug, pitch: 'A pitch.', steps: refs.map((ref) => ({ ref, note: 'Why.' })) });

const catalog = (c: Partial<Catalog>): Catalog => ({ sources: [], resources: [], labs: [], paths: [], ...c });

describe('buildTopicPage: resources', () => {
  it('keeps only the resources tagged with the topic, in catalog order', () => {
    const page = buildTopicPage(
      'transformers',
      catalog({
        sources: [source(1, 'a')],
        resources: [resource('one', 'a', ['transformers']), resource('two', 'a', ['inference']), resource('three', 'a', ['transformers', 'inference'])],
      }),
    );
    expect(page.resources.map((r) => r.title)).toEqual(['one', 'three']);
  });

  it('puts a resource with two topics on the page of each topic', () => {
    const c = catalog({ sources: [source(1, 'a')], resources: [resource('both', 'a', ['transformers', 'inference'])] });
    expect(buildTopicPage('transformers', c).resources).toHaveLength(1);
    expect(buildTopicPage('inference', c).resources).toHaveLength(1);
  });

  it('returns empty lists for a topic that nothing uses', () => {
    const page = buildTopicPage('build-it', catalog({ sources: [source(1, 'a')], resources: [resource('one', 'a', ['transformers'])] }));
    expect(page).toMatchObject({ resources: [], sources: [], labs: [], paths: [], minutes: 0, formats: [], levels: [0, 0, 0] });
  });
});

describe('buildTopicPage: sources and groups', () => {
  it('lists sources in plate order and skips a source with no resource on the topic', () => {
    const page = buildTopicPage(
      'embeddings',
      catalog({
        sources: [source(1, 'a'), source(2, 'b'), source(3, 'c')],
        // The resources arrive out of plate order on purpose: the plate order of `sources` must win.
        resources: [resource('c1', 'c', ['embeddings']), resource('b1', 'b', ['inference']), resource('a1', 'a', ['embeddings'])],
      }),
    );
    expect(page.sources.map((s) => s.source.slug)).toEqual(['a', 'c']);
  });

  it('keeps the catalog order of the items inside one source', () => {
    const page = buildTopicPage(
      'embeddings',
      catalog({
        sources: [source(1, 'a')],
        resources: [resource('x', 'a', ['embeddings']), resource('y', 'a', ['embeddings']), resource('z', 'a', ['embeddings'])],
      }),
    );
    expect(page.sources[0].items.map((r) => r.title)).toEqual(['x', 'y', 'z']);
  });

  it('splits the items of a source into runs of the same group label', () => {
    const page = buildTopicPage(
      'embeddings',
      catalog({
        sources: [source(1, 'a')],
        resources: [
          resource('1', 'a', ['embeddings'], { group: 'Lectures' }),
          resource('2', 'a', ['embeddings'], { group: 'Lectures' }),
          resource('3', 'a', ['embeddings']),
          resource('4', 'a', ['embeddings'], { group: 'Lectures' }),
        ],
      }),
    );
    expect(page.sources[0].groups.map((g) => [g.name, g.items.map((r) => r.title)])).toEqual([
      ['Lectures', ['1', '2']],
      [null, ['3']],
      ['Lectures', ['4']],
    ]);
  });

  it('does not lose a resource whose source is missing from the source list', () => {
    // The build guards against this, but the page code must not silently drop data if it ever happens.
    expect(() => buildTopicPage('embeddings', catalog({ sources: [], resources: [resource('1', 'ghost', ['embeddings'])] }))).toThrow(/ghost/);
  });
});

describe('buildTopicPage: totals', () => {
  it('counts the levels as beginner, intermediate, advanced', () => {
    const page = buildTopicPage(
      'math-stats',
      catalog({
        sources: [source(1, 'a')],
        resources: [
          resource('1', 'a', ['math-stats'], { level: 1 }),
          resource('2', 'a', ['math-stats'], { level: 1 }),
          resource('3', 'a', ['math-stats'], { level: 3 }),
          resource('4', 'a', ['inference'], { level: 2 }),
        ],
      }),
    );
    expect(page.levels).toEqual([2, 0, 1]);
  });

  it('adds up the minutes and treats a missing length as 0', () => {
    const page = buildTopicPage(
      'math-stats',
      catalog({
        sources: [source(1, 'a')],
        resources: [resource('1', 'a', ['math-stats'], { minutes: 10 }), resource('2', 'a', ['math-stats']), resource('3', 'a', ['math-stats'], { minutes: 25 })],
      }),
    );
    expect(page.minutes).toBe(35);
  });

  it('lists each format once, in the order the site uses everywhere else', () => {
    const page = buildTopicPage(
      'math-stats',
      catalog({
        sources: [source(1, 'a')],
        resources: [
          resource('1', 'a', ['math-stats'], { format: 'video' }),
          resource('2', 'a', ['math-stats'], { format: 'tool' }),
          resource('3', 'a', ['math-stats'], { format: 'video' }),
          resource('4', 'a', ['math-stats'], { format: 'article' }),
        ],
      }),
    );
    expect(page.formats).toEqual(['tool', 'article', 'video']);
  });
});

describe('buildTopicPage: labs and paths', () => {
  it('lists the labs tagged with the topic, in lab order', () => {
    const page = buildTopicPage(
      'inference',
      catalog({ labs: [lab('one', ['inference']), lab('two', ['transformers']), lab('three', ['transformers', 'inference'])] }),
    );
    expect(page.labs.map((l) => l.slug)).toEqual(['one', 'three']);
  });

  it('lists a path when a resource step or a lab step is on the topic, and counts those steps', () => {
    const page = buildTopicPage(
      'transformers',
      catalog({
        sources: [source(1, 'a')],
        resources: [resource('on', 'a', ['transformers']), resource('off', 'a', ['inference'])],
        labs: [lab('on-lab', ['transformers']), lab('off-lab', ['inference'])],
        paths: [
          path('mixed', ['r:a:on', 'l:on-lab', 'r:a:off', 'l:off-lab']),
          path('none', ['r:a:off', 'l:off-lab']),
          path('lab-only', ['l:on-lab']),
        ],
      }),
    );
    expect(page.paths.map((p) => [p.path.slug, p.steps])).toEqual([
      ['mixed', 2],
      ['lab-only', 1],
    ]);
  });

  it('ignores a path step that points at nothing', () => {
    const page = buildTopicPage(
      'transformers',
      catalog({ sources: [source(1, 'a')], resources: [resource('on', 'a', ['transformers'])], paths: [path('broken', ['r:a:gone', 'l:gone', 'r:a:on'])] }),
    );
    expect(page.paths.map((p) => [p.path.slug, p.steps])).toEqual([['broken', 1]]);
  });
});
