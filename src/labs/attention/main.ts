// Attention, step by step. Two modes: maths from scratch with random weights, and real GPT-2 heads.
import { initScratch } from './scratch';
import { initGpt2 } from './gpt2';

export function init(): void {
  initScratch();

  const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-atl-tab]'));
  const panels = new Map<string, HTMLElement>();
  tabs.forEach((t) => {
    const p = document.getElementById(t.getAttribute('aria-controls') ?? '');
    if (p) panels.set(t.dataset.atlTab ?? '', p);
  });
  let gpt2Started = false;

  const select = (name: string, focus = false) => {
    tabs.forEach((t) => {
      const on = t.dataset.atlTab === name;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      if (on && focus) t.focus();
    });
    panels.forEach((p, key) => {
      p.hidden = key !== name;
    });
    if (name === 'gpt2' && !gpt2Started) {
      gpt2Started = true;
      void initGpt2();
    }
    const url = new URL(location.href);
    url.hash = name === 'gpt2' ? 'gpt2' : '';
    history.replaceState(null, '', url.pathname + url.search + url.hash);
  };

  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t.dataset.atlTab ?? 'scratch'));
    t.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft' && e.key !== 'Home' && e.key !== 'End') return;
      e.preventDefault();
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : (i + (e.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
      select(tabs[next].dataset.atlTab ?? 'scratch', true);
    });
  });

  if (location.hash === '#gpt2') select('gpt2');
}
