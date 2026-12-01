import { defineConfig } from 'astro/config';

// Static output. Vercel serves `dist/` with no adapter.
export default defineConfig({
  output: 'static',
  trailingSlash: 'always',
  build: { format: 'directory' },
  devToolbar: { enabled: false },
  vite: {
    build: { target: 'es2022' },
  },
});
