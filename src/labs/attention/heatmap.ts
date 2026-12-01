// HTML builders for the attention lab: number heatmaps and small maps.
// Colours come from CSS (--pos, --neg, --surface, --sunken). Here we only set an opacity per cell.
import { fmt } from './logic';
import type { Matrix } from './logic';

export const esc = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** Token text for display. A leading space (GPT-2 tokens carry one) is shown as a faint dot. */
export function tokenHTML(t: string): string {
  if (t.startsWith(' ')) return `<i class="sp" aria-hidden="true">\u00b7</i>${esc(t.slice(1))}`;
  return esc(t);
}

/** Plain text of a token for labels and tooltips. */
export const tokenText = (t: string): string => t.replace(/\n/g, '\\n');

export type HeatKind = 'diverging' | 'sequential';

/** Fill strength for one cell, 0 to 0.5. Diverging: linear in |v| / vmax. Sequential: v in [0, vmax], eased so small weights still show. */
export function cellOpacity(v: number, vmax: number, kind: HeatKind): number {
  if (!Number.isFinite(v) || !(vmax > 0)) return 0;
  if (kind === 'sequential') return 0.5 * Math.pow(Math.min(1, Math.max(0, v) / vmax), 0.6);
  return 0.5 * Math.min(1, Math.abs(v) / vmax);
}

export interface HeatOptions {
  /** Accessible name of the table. */
  label: string;
  rows: string[];
  cols: string[];
  /** Header cells above groups of columns, such as Q | K | V. */
  groups?: { label: string; span: number }[];
  /** -Infinity marks a cell hidden by the mask. */
  cells: Matrix;
  kind: HeatKind;
  vmax: number;
  digits?: number;
  /** Print the numbers. Off for wide matrices, where each cell is too narrow. */
  numbers?: boolean;
  focus?: number;
  /** Row labels are buttons that focus a token. */
  rowButtons?: boolean;
  corner?: string;
  /** Column labels are tokens (written vertically). */
  tokenCols?: boolean;
  /** Append a column with the row sums. */
  sums?: boolean;
  /** Prefix for data-key, so focus can be restored after a redraw. */
  key: string;
  /** Row labels are tokens (use token formatting). */
  tokenRows?: boolean;
  /** Short name for tooltips on cells without numbers. */
  name?: string;
}

export function heatHTML(o: HeatOptions): string {
  const digits = o.digits ?? 2;
  const numbers = o.numbers !== false;
  const buttons = o.rowButtons !== false;
  const nCols = o.cols.length;

  let head = '';
  if (o.groups) {
    head += '<tr class="hm-groups"><td></td>';
    for (const g of o.groups) head += `<th scope="colgroup" colspan="${g.span}">${esc(g.label)}</th>`;
    if (o.sums) head += '<td></td>';
    head += '</tr>';
  }
  head += `<tr><td class="hm-corner">${o.corner ? esc(o.corner) : ''}</td>`;
  for (const c of o.cols) {
    head += o.tokenCols
      ? `<th scope="col" class="hm-col v"><span>${tokenHTML(c)}</span></th>`
      : `<th scope="col" class="hm-col">${esc(c)}</th>`;
  }
  if (o.sums) head += '<th scope="col" class="hm-col hm-sumh" title="Row sum">\u03a3</th>';
  head += '</tr>';

  let body = '';
  for (let i = 0; i < o.rows.length; i++) {
    const row = o.cells[i];
    const focused = o.focus === i;
    const label = o.tokenRows === false ? esc(o.rows[i]) : tokenHTML(o.rows[i]);
    body += `<tr${focused ? ' class="is-focus"' : ''}>`;
    body += buttons
      ? `<th scope="row" class="hm-row"><button type="button" class="hm-rb" data-row="${i}" data-key="${o.key}-r${i}" aria-pressed="${focused}" title="Focus on ${esc(tokenText(o.rows[i]))}">${label}</button></th>`
      : `<th scope="row" class="hm-row"><span class="hm-rb">${label}</span></th>`;
    let sum = 0;
    for (let j = 0; j < nCols; j++) {
      const v = row[j];
      if (v === -Infinity) {
        body += '<td class="c m">\u2013</td>';
        continue;
      }
      sum += v;
      const op = cellOpacity(v, o.vmax, o.kind);
      const sign = v < 0 ? 'n' : 'p';
      if (numbers) {
        body += `<td class="c ${sign}" style="--o:${op.toFixed(3)}">${fmt(v, digits)}</td>`;
      } else {
        const tip = `${o.name ?? 'value'}[${tokenText(o.rows[i])}, ${j + 1}] = ${fmt(v, 3)}`;
        body += `<td class="c thin ${sign}" style="--o:${op.toFixed(3)}" title="${esc(tip)}"></td>`;
      }
    }
    if (o.sums) body += `<td class="c hm-sum">${fmt(sum, 2)}</td>`;
    body += '</tr>';
  }

  const kindClass = o.kind === 'sequential' ? 'hm-seq' : 'hm-div';
  return (
    `<div class="hm-wrap" data-scroll role="region" aria-label="${esc(o.label)}">` +
    `<table class="hm ${kindClass}${numbers ? '' : ' hm-thin'}"><caption class="sr-only">${esc(o.label)}</caption>` +
    `<thead>${head}</thead><tbody>${body}</tbody></table></div>`
  );
}

/** A small map with no numbers: one rect per cell. Used for small multiples. */
export function miniMapHTML(A: Matrix, o: { causal: boolean; focus?: number }): string {
  const n = A.length;
  let rects = '';
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const hidden = A[i][j] === -Infinity || (o.causal && j > i);
      if (hidden) {
        rects += `<rect class="m" x="${j}" y="${i}" width="1" height="1"/>`;
        continue;
      }
      const op = cellOpacity(A[i][j], 1, 'sequential');
      if (op < 0.01) continue;
      rects += `<rect x="${j}" y="${i}" width="1" height="1" style="--o:${op.toFixed(2)}"/>`;
    }
  }
  const f = o.focus !== undefined && o.focus >= 0 && o.focus < n ? `<rect class="f" x="0" y="${o.focus}" width="${n}" height="1"/>` : '';
  return `<svg class="mini" viewBox="0 0 ${n} ${n}" aria-hidden="true" focusable="false" shape-rendering="crispEdges">${rects}${f}</svg>`;
}
