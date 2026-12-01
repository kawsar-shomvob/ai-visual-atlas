import { initLln } from './lln';
import { initClt } from './clt';
import { initBayes } from './bayes';
import { initOls } from './ols';
import { initMarkov } from './markov';
import { need } from './charts';

const SECTIONS = ['lln', 'clt', 'bayes', 'ols', 'markov'] as const;
type SectionId = (typeof SECTIONS)[number];

const isSection = (s: string): s is SectionId => (SECTIONS as readonly string[]).includes(s);

export function init(): void {
  const root = document.querySelector<HTMLElement>('[data-prob]');
  if (!root) return;

  const tabs = [...root.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
  const panes = [...root.querySelectorAll<HTMLElement>('[role="tabpanel"]')];

  function select(id: SectionId, focus = false): void {
    for (const t of tabs) {
      const on = t.dataset.tab === id;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      if (on && focus) t.focus();
    }
    for (const p of panes) p.hidden = p.dataset.pane !== id;
    history.replaceState(null, '', `#${id}`);
  }

  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t.dataset.tab as SectionId));
    t.addEventListener('keydown', (e) => {
      let j = -1;
      if (e.key === 'ArrowRight') j = (i + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') j = 0;
      else if (e.key === 'End') j = tabs.length - 1;
      if (j < 0) return;
      e.preventDefault();
      select(tabs[j].dataset.tab as SectionId, true);
    });
  });

  initLln(need(root, '[data-pane="lln"]'));
  initClt(need(root, '[data-pane="clt"]'));
  initBayes(need(root, '[data-pane="bayes"]'));
  initOls(need(root, '[data-pane="ols"]'));
  initMarkov(need(root, '[data-pane="markov"]'));

  const fromHash = () => {
    const h = location.hash.slice(1);
    if (isSection(h)) select(h);
  };
  window.addEventListener('hashchange', fromHash);
  const start = location.hash.slice(1);
  select(isSection(start) ? start : 'lln');
}
