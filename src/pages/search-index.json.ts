import { url } from '../lib/url';
import type { APIRoute } from 'astro';
import { resources } from '../data/resources';
import { sources, sourceBySlug } from '../data/sources';
import { labs } from '../data/labs';
import { paths } from '../data/paths';
import { topics } from '../data/topics';
import { topicPages } from '../data/topic-pages';
import { formatLabel } from '../lib/format';

/** Compact search index for the command palette. Fields: k kind, t title, s summary, u url, x extra, e external. */
export const GET: APIRoute = () => {
  const items = [
    ...labs.map((l) => ({ k: 'lab', t: l.title, s: l.tagline, u: url(`/labs/${l.slug}/`), x: 'Lab', e: 0 })),
    ...paths.map((p) => ({ k: 'path', t: p.title, s: p.pitch, u: url(`/paths/${p.slug}/`), x: `Path · ${p.steps.length} steps`, e: 0 })),
    ...topicPages.map((p) => ({ k: 'topic', t: topics[p.id].label, s: topics[p.id].blurb, u: url(`/topics/${p.id}/`), x: `Topic · ${p.resources.length} lessons`, e: 0 })),
    ...sources.map((s) => ({ k: 'source', t: s.name, s: s.blurb, u: url(`/sources/${s.slug}/`), x: `Source ${String(s.n).padStart(2, '0')} · ${s.by}`, e: 0 })),
    ...resources.map((r) => ({
      k: 'resource',
      t: r.title,
      s: r.summary,
      u: r.url,
      x: `${formatLabel(r.format)} · ${sourceBySlug(r.source)?.name ?? ''}`,
      e: 1,
    })),
  ];
  return new Response(JSON.stringify(items), { headers: { 'Content-Type': 'application/json; charset=utf-8' } });
};
