/* Small SVG chart helpers for the MoE lab. Charts are plain SVG strings that use CSS
   variables, so a theme change needs no redraw. */

const NS = 'http://www.w3.org/2000/svg';
const nf = new Intl.NumberFormat('en-US');

/** 12,345 */
export const int = (n: number): string => nf.format(Math.round(n));

/** Fixed decimals, or an en dash for NaN and Infinity. */
export const fx = (v: number, d = 3): string => (Number.isFinite(v) ? v.toFixed(d) : '–');

export const esc = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

export const reducedMotion = (): boolean => matchMedia('(prefers-reduced-motion: reduce)').matches;

function niceStep(range: number, target: number): number {
  const raw = range / Math.max(1, target);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
}

/** Round tick values between lo and hi. */
export function ticks(lo: number, hi: number, target = 5): number[] {
  if (!(hi > lo)) return [lo];
  const step = niceStep(hi - lo, target);
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-12 ? 0 : +v.toFixed(10));
  return out;
}

/** Round the top of an axis up to a nice value. */
export function niceCeil(v: number, target = 4): number {
  if (!(v > 0)) return 1;
  const step = niceStep(v, target);
  return Math.ceil(v / step - 1e-9) * step;
}

export function linear(d0: number, d1: number, r0: number, r1: number): (v: number) => number {
  const k = (r1 - r0) / (d1 - d0 || 1);
  return (v) => r0 + (v - d0) * k;
}

/** "M x y L x y ..." path through points. */
export function pathOf(points: [number, number][]): string {
  return points.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`).join('');
}

/** An SVG element that sizes itself from its host and redraws when the host changes size. */
export class Plot {
  readonly svg: SVGSVGElement;
  width = 0;
  height = 0;
  private readonly ro: ResizeObserver;
  private raf = 0;
  /** Runs after every redraw. Use it to add overlays that the draw function does not make. */
  afterDraw: (() => void) | null = null;

  constructor(
    readonly host: HTMLElement,
    label: string,
    private readonly size: (hostWidth: number) => { w: number; h: number },
    private readonly draw: (p: Plot) => string,
  ) {
    this.svg = document.createElementNS(NS, 'svg');
    this.svg.setAttribute('role', 'img');
    this.svg.setAttribute('aria-label', label);
    host.appendChild(this.svg);
    // Measure on the next frame, not inside the callback, to avoid a ResizeObserver loop warning.
    this.ro = new ResizeObserver(() => {
      cancelAnimationFrame(this.raf);
      this.raf = requestAnimationFrame(() => this.update());
    });
    this.ro.observe(host);
    this.update();
  }

  /** Re-measure the host, resize the SVG if needed, and redraw. */
  update(): void {
    const hw = Math.floor(this.host.clientWidth);
    if (hw <= 0) return;
    const { w, h } = this.size(hw);
    if (w !== this.width || h !== this.height) {
      this.width = w;
      this.height = h;
      this.svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
      this.svg.setAttribute('width', String(w));
      this.svg.setAttribute('height', String(h));
    }
    this.redraw();
  }

  redraw(): void {
    if (this.width <= 0) return;
    this.svg.innerHTML = this.draw(this);
    this.afterDraw?.();
  }

  setLabel(text: string): void {
    this.svg.setAttribute('aria-label', text);
  }
}

/** Call `fn` at most once per animation frame. */
export function frameThrottle(fn: () => void): () => void {
  let queued = false;
  return () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      fn();
    });
  };
}

/** Find an element that the page must contain. */
export function need<T extends Element = HTMLElement>(root: ParentNode, selector: string): T {
  const el = root.querySelector<T>(selector);
  if (!el) throw new Error(`MoE lab: missing ${selector}`);
  return el;
}
