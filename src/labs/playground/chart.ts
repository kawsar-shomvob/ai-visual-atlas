import type { History } from './logic';

const NS = 'http://www.w3.org/2000/svg';
const M = { l: 36, r: 10, t: 10, b: 22 };
const STEPS = [0.5, 0.75, 1, 1.5, 2, 3, 5, 10];

function el<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string> = {}): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}

const tick = (v: number) => (v === 0 ? '0' : String(Number(v.toFixed(2))));

/**
 * Loss per epoch for train and test. SVG, so the colours follow the page theme through CSS
 * classes: .pg-line.train, .pg-line.test, .pg-end, .pg-gridline, .pg-tick.
 */
export class LossChart {
  private w = 0;
  private h = 0;
  private readonly clipRect: SVGRectElement;
  private readonly yLines: SVGLineElement[] = [];
  private readonly yTicks: SVGTextElement[] = [];
  private readonly xTick0: SVGTextElement;
  private readonly xTick1: SVGTextElement;
  private readonly train: SVGPathElement;
  private readonly test: SVGPathElement;
  private readonly endTrain: SVGCircleElement;
  private readonly endTest: SVGCircleElement;

  constructor(private readonly svg: SVGSVGElement) {
    const defs = el('defs');
    const clip = el('clipPath', { id: 'pg-loss-clip' });
    this.clipRect = el('rect');
    clip.append(this.clipRect);
    defs.append(clip);
    svg.append(defs);
    for (let i = 0; i < 3; i++) {
      const line = el('line', { class: 'pg-gridline' });
      const t = el('text', { class: 'pg-tick', 'text-anchor': 'end' });
      this.yLines.push(line);
      this.yTicks.push(t);
      svg.append(line, t);
    }
    this.xTick0 = el('text', { class: 'pg-tick', 'text-anchor': 'start' });
    this.xTick1 = el('text', { class: 'pg-tick', 'text-anchor': 'end' });
    this.test = el('path', { class: 'pg-line test', 'clip-path': 'url(#pg-loss-clip)' });
    this.train = el('path', { class: 'pg-line train', 'clip-path': 'url(#pg-loss-clip)' });
    this.endTest = el('circle', { class: 'pg-end test', r: '3' });
    this.endTrain = el('circle', { class: 'pg-end train', r: '3' });
    svg.append(this.xTick0, this.xTick1, this.test, this.train, this.endTest, this.endTrain);
  }

  /** Read the element size. Returns true if it changed. */
  resize(): boolean {
    const r = this.svg.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width));
    const h = Math.max(1, Math.round(r.height));
    if (w === this.w && h === this.h) return false;
    this.w = w;
    this.h = h;
    this.svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    return true;
  }

  draw(hist: History): void {
    if (this.w === 0) this.resize();
    const { w, h } = this;
    const pw = Math.max(10, w - M.l - M.r);
    const ph = Math.max(10, h - M.t - M.b);
    const n = hist.epochs.length;
    let max = 0;
    for (let i = 0; i < n; i++) {
      max = Math.max(max, hist.trainLoss[i], hist.testLoss[i]);
    }
    const top = STEPS.find((s) => s >= max) ?? STEPS[STEPS.length - 1];
    const maxX = Math.max(1, n ? hist.epochs[n - 1] : 1);
    const X = (e: number) => M.l + (e / maxX) * pw;
    const Y = (v: number) => M.t + ph - (Math.min(v, top * 1.2) / top) * ph;

    this.clipRect.setAttribute('x', String(M.l));
    this.clipRect.setAttribute('y', String(M.t - 2));
    this.clipRect.setAttribute('width', String(pw));
    this.clipRect.setAttribute('height', String(ph + 4));

    for (let i = 0; i < 3; i++) {
      const v = (top * i) / 2;
      const y = Y(v);
      const line = this.yLines[i];
      line.setAttribute('x1', String(M.l));
      line.setAttribute('x2', String(M.l + pw));
      line.setAttribute('y1', String(y));
      line.setAttribute('y2', String(y));
      const t = this.yTicks[i];
      t.setAttribute('x', String(M.l - 6));
      t.setAttribute('y', String(y + 3.5));
      t.textContent = tick(v);
    }
    this.xTick0.setAttribute('x', String(M.l));
    this.xTick0.setAttribute('y', String(h - 6));
    this.xTick0.textContent = '0';
    this.xTick1.setAttribute('x', String(M.l + pw));
    this.xTick1.setAttribute('y', String(h - 6));
    this.xTick1.textContent = `${maxX} ${maxX === 1 ? 'epoch' : 'epochs'}`;

    const path = (ys: number[]) => {
      if (!n) return '';
      const parts = new Array<string>(n);
      for (let i = 0; i < n; i++) parts[i] = `${i ? 'L' : 'M'}${X(hist.epochs[i]).toFixed(1)} ${Y(ys[i]).toFixed(1)}`;
      return parts.join('');
    };
    this.train.setAttribute('d', path(hist.trainLoss));
    this.test.setAttribute('d', path(hist.testLoss));
    if (n) {
      this.endTrain.setAttribute('cx', String(X(hist.epochs[n - 1])));
      this.endTrain.setAttribute('cy', String(Y(hist.trainLoss[n - 1])));
      this.endTest.setAttribute('cx', String(X(hist.epochs[n - 1])));
      this.endTest.setAttribute('cy', String(Y(hist.testLoss[n - 1])));
    }
  }
}
