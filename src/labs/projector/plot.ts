// Canvas scatter plot: pan, zoom, hover, click, highlight. No data logic in here.
import { PALETTE_SIZE, SHAPES, type Shape } from './data';

export interface PlotHandlers {
  onSelect(index: number): void;
  /** Called when the pointer moves over a point (index) or leaves (-1). */
  onHover?(index: number): void;
}

export interface PlotView {
  cx: number;
  cy: number;
  scale: number;
}

interface Colours {
  surface: string;
  ink: string;
  ink2: string;
  ink3: string;
  rule: string;
  accent: string;
  series: string[];
  font: string;
}

const HIT_RADIUS = 11;
const FONT_SIZE = 11;

export class ScatterPlot {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly tip: HTMLElement;
  private colours: Colours;
  private width = 0;
  private height = 0;
  private dpr = 1;
  private frame = 0;

  private pos: Float64Array = new Float64Array(0);
  private n = 0;
  private category: Int32Array | null = null;
  private labels: string[] = [];
  private active: Uint8Array | null = null;
  private selected = -1;
  private neighbours: number[] = [];
  private hover = -1;
  private axisX = '';
  private axisY = '';
  private note = '';
  private showAxes = false;
  private tipText = (_i: number): string => '';

  view: PlotView = { cx: 0, cy: 0, scale: 1 };
  /** While true the view follows the data. Panning or zooming by hand turns it off. */
  autoFit = true;

  private drag: { x: number; y: number; cx: number; cy: number; moved: boolean; id: number } | null = null;
  private readonly resizeObserver: ResizeObserver;
  private readonly themeObserver: MutationObserver;
  private readonly touchStateListeners: (() => void)[] = [];

  constructor(
    private readonly host: HTMLElement,
    private readonly canvas: HTMLCanvasElement,
    tip: HTMLElement,
    private readonly handlers: PlotHandlers,
  ) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas is not available in this browser.');
    this.ctx = ctx;
    this.tip = tip;
    this.colours = this.readColours();
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    // Redraw when the theme changes, because the colours come from CSS variables.
    this.themeObserver = new MutationObserver(() => {
      this.colours = this.readColours();
      this.requestDraw();
    });
    this.themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointercancel', this.onPointerCancel);
    canvas.addEventListener('pointerleave', this.onPointerLeave);
    canvas.addEventListener('wheel', this.onWheel, { passive: false });
    canvas.addEventListener('keydown', this.onKeyDown);
    this.resize();
  }

  // ---------- data ----------

  setLayout(pos: Float64Array, n: number): void {
    this.pos = pos;
    this.n = n;
    this.hover = -1;
    this.hideTip();
    if (this.autoFit) this.fit();
    this.requestDraw();
  }

  setStyle(category: Int32Array | null, labels: string[], tipText: (i: number) => string): void {
    this.category = category;
    this.labels = labels;
    this.tipText = tipText;
    this.requestDraw();
  }

  setHighlight(active: Uint8Array | null, selected: number, neighbours: number[]): void {
    this.active = active;
    this.selected = selected;
    this.neighbours = neighbours;
    this.requestDraw();
  }

  setCaptions(axisX: string, axisY: string, note: string, showAxes: boolean): void {
    this.axisX = axisX;
    this.axisY = axisY;
    this.note = note;
    this.showAxes = showAxes;
    this.requestDraw();
  }

  // ---------- view ----------

  /** Fits all points into the plot with a margin. */
  fit(): void {
    if (this.n === 0 || this.width === 0) return;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < this.n; i++) {
      const x = this.pos[2 * i];
      const y = this.pos[2 * i + 1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const pad = 34;
    const rx = Math.max(maxX - minX, 1e-12);
    const ry = Math.max(maxY - minY, 1e-12);
    const scale = Math.min((this.width - 2 * pad) / rx, (this.height - 2 * pad) / ry);
    this.view = { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, scale: Number.isFinite(scale) && scale > 0 ? scale : 1 };
  }

  resetView(): void {
    this.autoFit = true;
    this.fit();
    this.updateTouch();
    this.requestDraw();
  }

  zoomBy(factor: number, anchorX = this.width / 2, anchorY = this.height / 2): void {
    const before = this.toWorld(anchorX, anchorY);
    this.view.scale *= factor;
    // Keep the point under the anchor where it was.
    this.view.cx = before.x - (anchorX - this.width / 2) / this.view.scale;
    this.view.cy = before.y + (anchorY - this.height / 2) / this.view.scale;
    this.autoFit = false;
    this.updateTouch();
    this.requestDraw();
  }

  panBy(dxPx: number, dyPx: number): void {
    this.view.cx -= dxPx / this.view.scale;
    this.view.cy += dyPx / this.view.scale;
    this.autoFit = false;
    this.updateTouch();
    this.requestDraw();
  }

  /** Screen position of a data point, in CSS pixels. */
  toScreen(x: number, y: number): { x: number; y: number } {
    return { x: this.width / 2 + (x - this.view.cx) * this.view.scale, y: this.height / 2 - (y - this.view.cy) * this.view.scale };
  }

  toWorld(sx: number, sy: number): { x: number; y: number } {
    return { x: this.view.cx + (sx - this.width / 2) / this.view.scale, y: this.view.cy - (sy - this.height / 2) / this.view.scale };
  }

  // ---------- drawing ----------

  requestDraw(): void {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  private readColours(): Colours {
    const css = getComputedStyle(document.documentElement);
    const get = (name: string) => css.getPropertyValue(name).trim();
    return {
      surface: get('--surface'),
      ink: get('--ink'),
      ink2: get('--ink-2'),
      ink3: get('--ink-3'),
      rule: get('--rule'),
      accent: get('--accent'),
      series: Array.from({ length: PALETTE_SIZE }, (_, i) => get(`--c${i + 1}`)),
      font: get('--font-mono') || 'monospace',
    };
  }

  private resize(): void {
    const rect = this.host.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (w === this.width && h === this.height && dpr === this.dpr) return;
    this.width = w;
    this.height = h;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    if (this.autoFit) this.fit();
    this.draw();
  }

  private radius(): number {
    return this.n > 1000 ? 3 : this.n > 300 ? 3.6 : 4.6;
  }

  private shapePath(shape: Shape, x: number, y: number, r: number): void {
    const c = this.ctx;
    c.beginPath();
    if (shape === 'circle') c.arc(x, y, r, 0, Math.PI * 2);
    else if (shape === 'square') c.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8);
    else {
      c.moveTo(x, y - r * 1.15);
      c.lineTo(x + r * 1.1, y + r * 0.85);
      c.lineTo(x - r * 1.1, y + r * 0.85);
      c.closePath();
    }
  }

  private styleOf(i: number): { colour: string; shape: Shape } {
    if (!this.category) return { colour: this.colours.ink2, shape: 'circle' };
    const k = this.category[i];
    return { colour: this.colours.series[k % PALETTE_SIZE], shape: SHAPES[Math.floor(k / PALETTE_SIZE) % SHAPES.length] };
  }

  draw(): void {
    const { ctx, colours: col, width: w, height: h } = this;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = col.surface;
    ctx.fillRect(0, 0, w, h);
    if (this.n === 0) return;

    if (this.showAxes) {
      const o = this.toScreen(0, 0);
      ctx.strokeStyle = col.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (o.x > 0 && o.x < w) {
        ctx.moveTo(Math.round(o.x) + 0.5, 0);
        ctx.lineTo(Math.round(o.x) + 0.5, h);
      }
      if (o.y > 0 && o.y < h) {
        ctx.moveTo(0, Math.round(o.y) + 0.5);
        ctx.lineTo(w, Math.round(o.y) + 0.5);
      }
      ctx.stroke();
    }

    const r = this.radius();
    const dim = this.active !== null;
    const margin = r + 2;
    const sx = new Float32Array(this.n);
    const sy = new Float32Array(this.n);
    for (let i = 0; i < this.n; i++) {
      sx[i] = w / 2 + (this.pos[2 * i] - this.view.cx) * this.view.scale;
      sy[i] = h / 2 - (this.pos[2 * i + 1] - this.view.cy) * this.view.scale;
    }
    // Two passes: dimmed points first, then the active ones on top.
    for (const pass of dim ? [0, 1] : [1]) {
      ctx.globalAlpha = pass === 0 ? 0.16 : dim ? 1 : 0.88;
      for (let i = 0; i < this.n; i++) {
        const isActive = !dim || this.active![i] === 1;
        if ((pass === 1) !== isActive) continue;
        if (sx[i] < -margin || sx[i] > w + margin || sy[i] < -margin || sy[i] > h + margin) continue;
        const { colour, shape } = this.styleOf(i);
        this.shapePath(shape, sx[i], sy[i], r);
        ctx.fillStyle = colour;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = col.surface;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Selection: lines to the neighbours, rings, and labels.
    const sel = this.selected;
    if (sel >= 0 && sel < this.n) {
      ctx.strokeStyle = col.accent;
      ctx.globalAlpha = 0.35;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const nb of this.neighbours) {
        ctx.moveTo(sx[sel], sy[sel]);
        ctx.lineTo(sx[nb], sy[nb]);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = col.ink;
      ctx.lineWidth = 1.5;
      for (const nb of this.neighbours) {
        ctx.beginPath();
        ctx.arc(sx[nb], sy[nb], r + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.strokeStyle = col.accent;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(sx[sel], sy[sel], r + 5, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (this.hover >= 0 && this.hover < this.n) {
      ctx.strokeStyle = col.ink;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sx[this.hover], sy[this.hover], r + 3, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Text labels for the few points that matter.
    ctx.font = `${FONT_SIZE}px ${col.font}`;
    ctx.textBaseline = 'middle';
    const labelled = new Set<number>();
    if (sel >= 0) labelled.add(sel);
    this.neighbours.forEach((nb) => labelled.add(nb));
    if (this.hover >= 0) labelled.add(this.hover);
    if (dim && this.active) {
      let shown = 0;
      for (let i = 0; i < this.n && shown < 24; i++) {
        if (this.active[i] === 1) {
          labelled.add(i);
          shown++;
        }
      }
    }
    for (const i of labelled) {
      if (sx[i] < 0 || sx[i] > w || sy[i] < 0 || sy[i] > h) continue;
      const text = this.labels[i] ?? '';
      if (!text) continue;
      const tw = ctx.measureText(text).width;
      const left = sx[i] + r + 6 + tw > w - 4;
      const x = left ? sx[i] - r - 6 : sx[i] + r + 6;
      ctx.textAlign = left ? 'right' : 'left';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = col.surface;
      ctx.strokeText(text, x, sy[i]);
      ctx.fillStyle = i === sel ? col.accent : col.ink;
      ctx.fillText(text, x, sy[i]);
    }

    // Axis captions.
    ctx.fillStyle = col.ink3;
    ctx.font = `11px ${col.font}`;
    if (this.axisX) {
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(this.axisX, w / 2, h - 8);
    }
    if (this.axisY) {
      ctx.save();
      ctx.translate(14, h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(this.axisY, 0, 0);
      ctx.restore();
    }
    if (this.note) {
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(this.note, 10, 18);
    }
  }

  // ---------- picking and tooltip ----------

  /** Index of the point nearest to the pointer within a few pixels, or -1. */
  pick(px: number, py: number): number {
    let best = -1;
    let bestD = HIT_RADIUS * HIT_RADIUS;
    for (let i = 0; i < this.n; i++) {
      if (this.active && this.active[i] === 0) continue;
      const p = this.toScreen(this.pos[2 * i], this.pos[2 * i + 1]);
      const d = (p.x - px) ** 2 + (p.y - py) ** 2;
      if (d <= bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }

  private showTip(i: number, px: number, py: number): void {
    const text = this.tipText(i);
    if (!text) return this.hideTip();
    this.tip.textContent = text;
    this.tip.hidden = false;
    const tw = this.tip.offsetWidth;
    const th = this.tip.offsetHeight;
    const x = px + 14 + tw > this.width ? px - 14 - tw : px + 14;
    const y = py + 14 + th > this.height ? py - 14 - th : py + 14;
    this.tip.style.transform = `translate(${Math.max(4, x)}px, ${Math.max(4, y)}px)`;
  }

  private hideTip(): void {
    this.tip.hidden = true;
  }

  private localPoint(e: PointerEvent | WheelEvent): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  // ---------- input ----------

  private onPointerDown = (e: PointerEvent): void => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const p = this.localPoint(e);
    this.drag = { x: p.x, y: p.y, cx: this.view.cx, cy: this.view.cy, moved: false, id: e.pointerId };
    this.canvas.setPointerCapture(e.pointerId);
  };

  private onPointerMove = (e: PointerEvent): void => {
    const p = this.localPoint(e);
    if (this.drag && this.drag.id === e.pointerId) {
      const dx = p.x - this.drag.x;
      const dy = p.y - this.drag.y;
      if (!this.drag.moved && Math.hypot(dx, dy) > 4) this.drag.moved = true;
      if (this.drag.moved) {
        this.view.cx = this.drag.cx - dx / this.view.scale;
        this.view.cy = this.drag.cy + dy / this.view.scale;
        this.autoFit = false;
        this.hideTip();
        this.updateTouch();
        this.requestDraw();
        return;
      }
    }
    if (e.pointerType === 'touch') return;
    const i = this.pick(p.x, p.y);
    if (i !== this.hover) {
      this.hover = i;
      this.canvas.style.cursor = i >= 0 ? 'pointer' : '';
      this.handlers.onHover?.(i);
      this.requestDraw();
    }
    if (i >= 0) this.showTip(i, p.x, p.y);
    else this.hideTip();
  };

  private onPointerUp = (e: PointerEvent): void => {
    const d = this.drag;
    this.drag = null;
    if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
    if (d && !d.moved) {
      const p = this.localPoint(e);
      this.handlers.onSelect(this.pick(p.x, p.y));
    }
  };

  private onPointerCancel = (): void => {
    this.drag = null;
  };

  private onPointerLeave = (): void => {
    if (this.hover !== -1) {
      this.hover = -1;
      this.handlers.onHover?.(-1);
      this.requestDraw();
    }
    this.hideTip();
  };

  private onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    const p = this.localPoint(e);
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    this.zoomBy(Math.exp(-e.deltaY * unit * 0.0015), p.x, p.y);
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    const step = 40;
    switch (e.key) {
      case 'ArrowLeft': this.panBy(step, 0); break;
      case 'ArrowRight': this.panBy(-step, 0); break;
      case 'ArrowUp': this.panBy(0, step); break;
      case 'ArrowDown': this.panBy(0, -step); break;
      case '+': case '=': this.zoomBy(1.3); break;
      case '-': case '_': this.zoomBy(1 / 1.3); break;
      case '0': this.resetView(); break;
      default: return;
    }
    e.preventDefault();
  };

  /** Let the page scroll with a finger until the plot is zoomed in, then let the finger pan. */
  private updateTouch(): void {
    this.canvas.style.touchAction = this.autoFit ? 'pan-y' : 'none';
  }

  destroy(): void {
    this.resizeObserver.disconnect();
    this.themeObserver.disconnect();
    cancelAnimationFrame(this.frame);
    this.touchStateListeners.length = 0;
  }
}
