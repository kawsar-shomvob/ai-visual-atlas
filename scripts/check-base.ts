/**
 * Guards the base path of a built site. Run after a build: npm run check:base
 *
 * With BASE_PATH set (GitHub Pages), every root-relative link or asset in the built HTML,
 * and every internal link in search-index.json, must start with the base. A link that
 * does not would work on Vercel and break on GitHub Pages.
 * With no BASE_PATH, the script checks nothing and exits 0.
 */
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const base = (process.env.BASE_PATH ?? '').replace(/\/+$/, '');
const dist = new URL('../dist', import.meta.url).pathname;

if (!base) {
  console.log('check:base skipped (BASE_PATH is not set).');
  process.exit(0);
}

const files: string[] = [];
(function walk(dir: string) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else files.push(p);
  }
})(dist);

const problems: string[] = [];
const onBase = (u: string) => u === base || u.startsWith(`${base}/`);
let checked = 0;

for (const file of files.filter((f) => f.endsWith('.html'))) {
  const html = readFileSync(file, 'utf8');
  const page = '/' + relative(dist, file);
  // Match real attributes only: a leading space rules out data-*-src and similar names.
  for (const m of html.matchAll(/\s(?:href|src|action|poster)="(\/[^"]*)"/g)) {
    const u = m[1];
    if (u.startsWith('//')) continue; // protocol-relative: an external host
    checked++;
    if (!onBase(u)) problems.push(`${page}: ${u} does not start with ${base}`);
    else {
      // The target must exist in the build: a file, or a folder with index.html.
      const rel = u.slice(base.length).split(/[?#]/)[0];
      const t = join(dist, rel);
      if (!existsSync(t) && !existsSync(join(t, 'index.html'))) problems.push(`${page}: ${u} points at nothing in the build`);
    }
  }
}

const idx = join(dist, 'search-index.json');
if (existsSync(idx)) {
  for (const it of JSON.parse(readFileSync(idx, 'utf8')) as { u: string; e: 0 | 1 }[]) {
    if (it.e) continue;
    checked++;
    if (!onBase(it.u)) problems.push(`search-index.json: ${it.u} does not start with ${base}`);
  }
}

console.log(`check:base: ${checked} root-relative links checked against base "${base}", ${problems.length} problem(s).`);
for (const p of problems.slice(0, 20)) console.log('  ' + p);
process.exit(problems.length ? 1 : 0);
