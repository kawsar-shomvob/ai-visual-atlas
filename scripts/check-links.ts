/**
 * Checks every outgoing URL in the catalog. Run: npm run links
 * - 2xx after redirects: ok
 * - 403, 429 or 999: "blocked" (the site refuses bots; check by hand)
 * - anything else: broken. The script exits with code 1 if any link is broken.
 * YouTube watch links are checked through oEmbed, because a missing video still returns HTTP 200.
 */
import { writeFileSync } from 'node:fs';
import { sources } from '../src/data/sources';
import { resources } from '../src/data/resources';

const UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36';

const urls = new Map<string, string>(); // url -> where it is used
const add = (u: string | undefined, where: string) => {
  if (u && /^https?:/.test(u)) urls.set(u.split('#')[0], where);
};
for (const s of sources) {
  add(s.url, `source ${s.slug}`);
  add(s.repo, `source ${s.slug} (repo)`);
  add(s.license?.url, `source ${s.slug} (licence)`);
}
for (const r of resources) {
  add(r.url, r.id);
  for (const p of r.parts ?? []) add(p.url, `${r.id} (part)`);
}

type Result = { url: string; where: string; status: number | string; kind: 'ok' | 'blocked' | 'broken'; final?: string };

async function check(url: string, where: string): Promise<Result> {
  const yt = url.match(/youtube\.com\/watch\?v=([\w-]{11})/);
  // GitHub throttles scripts on blob pages (503), so check the raw file instead.
  const blob = url.match(/^https:\/\/github\.com\/([^/]+)\/([^/]+)\/blob\/(.+)$/);
  const target = yt ? `https://www.youtube.com/oembed?url=${encodeURIComponent(url)}&format=json` : blob ? `https://raw.githubusercontent.com/${blob[1]}/${blob[2]}/${blob[3]}` : url;
  for (let attempt = 0; attempt < 2; attempt++) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 25000);
    try {
      const res = await fetch(target, { redirect: 'follow', signal: ctl.signal, headers: { 'User-Agent': UA, Accept: 'text/html,*/*' } });
      ctl.abort(); // headers are enough
      const s = res.status;
      if (s >= 200 && s < 300) return { url, where, status: s, kind: 'ok', final: res.url !== target ? res.url : undefined };
      if (s === 403 || s === 429 || s === 999) return { url, where, status: s, kind: 'blocked' };
      if (attempt === 1 || s === 404 || s === 410) return { url, where, status: s, kind: 'broken' };
    } catch (e) {
      if (attempt === 1) return { url, where, status: (e as Error).name === 'AbortError' ? 'timeout' : String((e as Error).cause ?? (e as Error).message).slice(0, 60), kind: 'broken' };
    } finally {
      clearTimeout(timer);
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
  return { url, where, status: 'unknown', kind: 'broken' };
}

async function main() {
  const entries = [...urls.entries()];
  const results: Result[] = [];
  let i = 0;
  const workers = Array.from({ length: 8 }, async () => {
    while (i < entries.length) {
      const [u, w] = entries[i++];
      results.push(await check(u, w));
    }
  });
  await Promise.all(workers);

  const by = (k: Result['kind']) => results.filter((r) => r.kind === k);
  console.log(`Checked ${results.length} unique URLs: ${by('ok').length} ok, ${by('blocked').length} blocked (bot protection), ${by('broken').length} broken`);
  for (const r of by('blocked')) console.log(`  BLOCKED ${r.status} ${r.url}  [${r.where}]`);
  for (const r of by('broken')) console.log(`  BROKEN  ${r.status} ${r.url}  [${r.where}]`);
  const moved = by('ok').filter((r) => r.final && new URL(r.final).pathname.replace(/\/$/, '') !== new URL(r.url).pathname.replace(/\/$/, ''));
  for (const r of moved) console.log(`  MOVED   ${r.url} -> ${r.final}  [${r.where}]`);

  writeFileSync(
    new URL('../docs/link-report.json', import.meta.url),
    JSON.stringify({ checkedAt: new Date().toISOString(), total: results.length, ok: by('ok').length, blocked: by('blocked').map((r) => r.url), broken: by('broken').map((r) => ({ url: r.url, status: r.status })) }, null, 2) + '\n',
  );
  process.exit(by('broken').length ? 1 : 0);
}

main();
