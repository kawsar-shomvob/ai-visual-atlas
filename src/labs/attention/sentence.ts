// The sentence strip with arcs, and the bar list, for one focused token.
import { fmt, entropyBits, maxWeight } from './logic';
import { esc, tokenHTML, tokenText } from './heatmap';

export interface SentenceView {
  tokens: string[];
  /** Attention weights of the focused token over all keys. Hidden keys hold 0. */
  weights: number[];
  /** Keys the mask hides from the focused token. */
  hidden: boolean[];
  focus: number;
}

const ARC_H = 96;

/** Opacity and width both follow the weight. */
export const arcOpacity = (w: number): number => 0.15 + 0.85 * Math.sqrt(Math.min(1, Math.max(0, w)));
export const arcWidth = (w: number): number => 1 + 5 * Math.min(1, Math.max(0, w));

export function sentenceHTML(v: SentenceView, keyPrefix: string): string {
  const toks = v.tokens
    .map((t, i) => {
      const w = v.weights[i];
      const hid = v.hidden[i];
      const op = hid ? 0 : 0.5 * Math.pow(Math.min(1, w), 0.6);
      return (
        `<button type="button" class="sv-tok${i === v.focus ? ' is-focus' : ''}${hid ? ' is-hidden' : ''}" data-row="${i}" data-w="${hid ? 0 : w}" ` +
        `data-key="${keyPrefix}-t${i}" aria-pressed="${i === v.focus}" ` +
        `aria-label="${esc(tokenText(t))}, weight ${hid ? 'hidden by mask' : fmt(w, 2)}" style="--o:${op.toFixed(3)}"><span>${tokenHTML(t)}</span></button>`
      );
    })
    .join('');

  const bars = v.tokens
    .map((t, i) => {
      const w = v.weights[i];
      const hid = v.hidden[i];
      return (
        `<li class="sv-bar${hid ? ' is-hidden' : ''}${i === v.focus ? ' is-self' : ''}">` +
        `<span class="sv-bt mono">${tokenHTML(t)}</span>` +
        `<span class="sv-track" aria-hidden="true"><i style="width:${hid ? 0 : (w * 100).toFixed(2)}%"></i></span>` +
        `<span class="sv-bn mono num">${hid ? '\u2013' : fmt(w, 2)}</span></li>`
      );
    })
    .join('');

  const visible = v.weights.filter((_, i) => !v.hidden[i]);
  const focusLabel = tokenText(v.tokens[v.focus] ?? '');
  const summary = `Attention from ${focusLabel}: largest weight ${fmt(maxWeight(visible), 2)}, entropy ${fmt(entropyBits(visible), 2)} bits.`;

  return (
    `<div class="sv" data-arcs>` +
    `<div class="sv-scroll" data-scroll role="region" aria-label="Sentence with arcs from ${esc(focusLabel)}. Select a token to focus it.">` +
    `<div class="sv-inner"><svg class="sv-arcs" aria-hidden="true" focusable="false"></svg>` +
    `<div class="sv-tokens">${toks}</div></div></div>` +
    `<ul class="sv-bars" aria-label="${esc(summary)}">${bars}</ul>` +
    `</div>`
  );
}

/** Measure the token buttons and draw the arcs. Call after the HTML is in the document, and again on resize. */
export function drawArcs(root: HTMLElement): void {
  const inner = root.querySelector<HTMLElement>('.sv-inner');
  const svg = root.querySelector<SVGSVGElement>('.sv-arcs');
  if (!inner || !svg) return;
  const toks = Array.from(inner.querySelectorAll<HTMLElement>('.sv-tok'));
  const box = inner.getBoundingClientRect();
  if (box.width === 0 || toks.length === 0) return;
  const focusIdx = toks.findIndex((t) => t.classList.contains('is-focus'));
  if (focusIdx < 0) return;

  const cx = toks.map((t) => {
    const r = t.getBoundingClientRect();
    return r.left - box.left + r.width / 2;
  });
  const y = ARC_H;
  const x0 = cx[focusIdx];
  const arcs: { w: number; d: string }[] = [];
  toks.forEach((t, i) => {
    const w = Number(t.dataset.w ?? 0);
    if (!(w >= 0.01)) return;
    let d: string;
    if (i === focusIdx) {
      d = `M${(x0 - 7).toFixed(1)},${y} C${(x0 - 9).toFixed(1)},${y - 26} ${(x0 + 9).toFixed(1)},${y - 26} ${(x0 + 7).toFixed(1)},${y}`;
    } else {
      const x1 = cx[i];
      const rx = Math.abs(x1 - x0) / 2;
      const ry = Math.min(ARC_H - 6, rx);
      d = `M${x0.toFixed(1)},${y} A${rx.toFixed(1)},${ry.toFixed(1)} 0 0 ${x1 > x0 ? 1 : 0} ${x1.toFixed(1)},${y}`;
    }
    arcs.push({ w, d });
  });
  arcs.sort((a, b) => a.w - b.w); // strongest on top
  svg.setAttribute('viewBox', `0 0 ${box.width.toFixed(1)} ${ARC_H}`);
  svg.setAttribute('width', box.width.toFixed(1));
  svg.setAttribute('height', String(ARC_H));
  svg.innerHTML = arcs
    .map((a) => `<path d="${a.d}" style="stroke-width:${arcWidth(a.w).toFixed(2)}px;stroke-opacity:${arcOpacity(a.w).toFixed(3)}"/>`)
    .join('');
}

/** Scroll the strip so the focused token is in view. Call when the focus changes, not on every redraw. */
export function revealFocus(root: HTMLElement): void {
  const sc = root.querySelector<HTMLElement>('.sv-scroll');
  const tok = root.querySelector<HTMLElement>('.sv-tok.is-focus');
  if (!sc || !tok || sc.scrollWidth <= sc.clientWidth) return;
  sc.scrollLeft = Math.max(0, tok.offsetLeft + tok.offsetWidth / 2 - sc.clientWidth / 2);
}
