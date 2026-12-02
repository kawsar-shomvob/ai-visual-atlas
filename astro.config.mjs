import { defineConfig } from 'astro/config';

// BASE_PATH is set for GitHub Pages ("/ai-visual-atlas"). Vercel and local builds leave it unset and serve from "/".
// SITE_URL is the origin ("https://<user>.github.io"). It is optional.
const base = (process.env.BASE_PATH ?? '').replace(/\/+$/, '') || '/';

// Static output. Vercel and GitHub Pages both serve `dist/` with no adapter.
export default defineConfig({
  output: 'static',
  site: process.env.SITE_URL || undefined,
  base,
  trailingSlash: 'always',
  build: { format: 'directory' },
  devToolbar: { enabled: false },
  vite: {
    build: { target: 'es2022' },
  },
});
