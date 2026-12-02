/**
 * Base-path helper.
 *
 * A GitHub Pages project site lives under /<repo>/, so every root-relative URL must start
 * with that base. Vercel and local builds use "/". The base comes from astro.config.mjs,
 * which reads the BASE_PATH environment variable.
 */

/** Pure form, so tests can try any base. `base` has no trailing slash ("" or "/ai-visual-atlas"). */
export function withBase(base: string, path: string): string {
  // External URLs, protocol-relative URLs, hash links and query-only links pass through.
  if (/^(?:[a-z][a-z0-9+.-]*:|\/\/|#|\?)/i.test(path)) return path;
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

const BASE = import.meta.env.BASE_URL.replace(/\/+$/, '');

/** Prefix a root-relative path such as "/labs/" with the site's base path. */
export const url = (path: string): string => withBase(BASE, path);
