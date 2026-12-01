// Page chrome: theme toggle now; the search palette is added in palette.ts.
const root = document.documentElement;

function setTheme(t: 'light' | 'dark') {
  root.dataset.theme = t;
  try { localStorage.setItem('atlas:theme', t); } catch { /* private mode */ }
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#0f1114' : '#f6f4ee');
}

document.querySelectorAll<HTMLButtonElement>('[data-theme-toggle]').forEach((b) => {
  b.addEventListener('click', () => setTheme(root.dataset.theme === 'dark' ? 'light' : 'dark'));
});

// Lazy-load the search palette only if the page has a trigger.
if (document.querySelector('[data-palette-open]')) {
  import('./palette').then((m) => m.initPalette()).catch(() => { /* palette is optional */ });
}
