// Entry point for the tokenizer lab: two views behind a segmented control.
import { initBpe } from './bpe-view';
import { initTokenize } from './tokenize-view';
import { need } from './dom';

export function init(): void {
  const root = document.getElementById('tk-lab');
  if (!root) return;

  const tabs = Array.from(root.querySelectorAll<HTMLButtonElement>('[role="tab"]'));
  const select = (tab: HTMLButtonElement): void => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      const panel = document.getElementById(t.getAttribute('aria-controls') ?? '');
      if (panel) panel.hidden = !on;
    }
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', (e) => {
      const to = e.key === 'ArrowRight' ? (i + 1) % tabs.length : e.key === 'ArrowLeft' ? (i - 1 + tabs.length) % tabs.length : e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : -1;
      if (to < 0) return;
      e.preventDefault();
      tabs[to].focus();
      select(tabs[to]);
    });
  });

  initTokenize(need<HTMLElement>(root, '#view-tokenize'));
  initBpe(need<HTMLElement>(root, '#view-bpe'));
  root.dataset.ready = 'true';
}
