import type { Network } from './logic';
import { signedColor, type Palette, type RGB } from './colors';

const NS = 'http://www.w3.org/2000/svg';

/** Size of one neuron box, in CSS pixels. */
export const NODE = 28;
/** Vertical distance between neuron boxes. */
const PITCH = 36;
/** Most neurons a hidden layer can hold. */
const MAX_NEURONS = 8;
/** Fewest vertical slots the diagram reserves, so a small network does not look cramped. */
const MIN_ROWS = 5;
/** Header row above the columns: column titles and the neuron steppers. */
const HEAD = 36;
/** Room to the left of the inputs for their labels. */
const LEFT = 48;
/** Room to the right of the output so its column title fits. */
const RIGHT = 30;
/** Smallest distance between two columns. Below this the diagram scrolls sideways. */
const MIN_STEP = 64;
/** Cells per side of each neuron's output heatmap. */
export const TILE = 10;

export interface Structure {
  inputLabels: string[];
  hidden: number[];
}

export interface DiagramHooks {
  /** A neuron stepper was pressed for hidden layer `layer` (0-based). */
  onNeurons(layer: number, delta: 1 | -1): void;
}

interface NodeGeo {
  col: number;
  idx: number;
  x: number;
  y: number;
}
interface LinkGeo {
  col: number;
  i: number;
  j: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  d: string;
  el: SVGPathElement;
  style: string;
}
interface Stepper {
  wrap: HTMLElement;
  dec: HTMLButtonElement;
  inc: HTMLButtonElement;
  count: HTMLElement;
}

function svgEl<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string> = {}): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

const signed = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(3)}`;

/** Link width and opacity from a weight. Both grow with |w| and saturate. */
function linkStyle(w: number): { width: number; opacity: number } {
  const a = Math.min(Math.abs(w), 3);
  return { width: 0.6 + a * 1.6, opacity: Math.min(0.9, 0.14 + 0.7 * Math.min(1, a / 1.5)) };
}

/**
 * The network as an SVG diagram. Links and frames are SVG; each neuron's output heatmap is drawn on a
 * canvas layer behind it. Links carry the weight: width is |w|, blue is positive, amber is negative.
 */
export class NetworkDiagram {
  private readonly inner = document.createElement('div');
  private readonly head = document.createElement('div');
  private readonly heat = document.createElement('canvas');
  private readonly svg = svgEl('svg', { class: 'pg-net-svg', role: 'img' });
  private readonly tip = document.createElement('div');
  private readonly ctx: CanvasRenderingContext2D;
  private readonly tile = document.createElement('canvas');
  private readonly tileCtx: CanvasRenderingContext2D;
  private readonly tileImg: ImageData;
  private readonly tmp: RGB = [0, 0, 0];
  private struct: Structure = { inputLabels: [], hidden: [] };
  private nodes: NodeGeo[][] = [];
  private links: LinkGeo[] = [];
  private linkRange: Array<[number, number]> = [];
  private hot: SVGPathElement | null = null;
  private frames: SVGRectElement[][] = [];
  private steppers: Stepper[] = [];
  private W = 0;
  private H = 0;
  private dpr = 1;
  private net: Network | null = null;
  private caps: Float64Array[] | null = null;
  private pal: Palette | null = null;

  constructor(private readonly scroll: HTMLElement, private readonly hooks: DiagramHooks) {
    this.inner.className = 'pg-net-inner';
    this.head.className = 'pg-net-head';
    this.heat.className = 'pg-net-heat';
    this.heat.setAttribute('aria-hidden', 'true');
    this.tip.className = 'pg-tip';
    this.tip.hidden = true;
    this.tip.setAttribute('aria-hidden', 'true');
    this.inner.append(this.heat, this.svg, this.head, this.tip);
    scroll.append(this.inner);
    const ctx = this.heat.getContext('2d');
    const tctx = this.tile.getContext('2d');
    if (!ctx || !tctx) throw new Error('Canvas 2D is not available');
    this.ctx = ctx;
    this.tileCtx = tctx;
    this.tile.width = TILE;
    this.tile.height = TILE;
    this.tileImg = tctx.createImageData(TILE, TILE);
    this.svg.addEventListener('pointermove', (e) => this.onMove(e));
    this.svg.addEventListener('pointerdown', (e) => this.onMove(e));
    this.svg.addEventListener('pointerleave', () => this.hideTip());
    this.svg.addEventListener('pointercancel', () => this.hideTip());
  }

  /** Set layer sizes and rebuild. */
  setStructure(s: Structure): void {
    const layersChanged = s.hidden.length !== this.struct.hidden.length;
    this.struct = { inputLabels: s.inputLabels.slice(), hidden: s.hidden.slice() };
    // The cached network belongs to the old structure. update() supplies the new one right after.
    this.net = null;
    this.caps = null;
    if (layersChanged || this.steppers.length !== s.hidden.length) this.buildHead();
    this.build();
    this.updateSteppers();
    const hid = s.hidden.length ? `${s.hidden.length} hidden ${s.hidden.length === 1 ? 'layer' : 'layers'} of ${s.hidden.join(', ')} neurons` : 'no hidden layers';
    this.svg.setAttribute(
      'aria-label',
      `Network diagram: ${s.inputLabels.length} input ${s.inputLabels.length === 1 ? 'feature' : 'features'} (${s.inputLabels.join(', ')}), ${hid}, one output neuron. Lines show weights: blue is positive, amber is negative.`,
    );
  }

  /** Re-measure the container and rebuild the geometry if the width changed. */
  resize(): void {
    const needs = Math.max(this.scroll.clientWidth, this.minWidth());
    if (Math.abs(needs - this.W) > 0.5 || this.dpr !== Math.min(window.devicePixelRatio || 1, 3)) {
      this.build();
      this.drawTiles();
    }
  }

  private minWidth(): number {
    const cols = this.struct.hidden.length + 2;
    return LEFT + RIGHT + NODE + (cols - 1) * MIN_STEP;
  }

  private buildHead(): void {
    this.head.replaceChildren();
    this.steppers = [];
    const titleIn = document.createElement('span');
    titleIn.className = 'pg-coltitle';
    titleIn.textContent = 'Inputs';
    this.head.append(titleIn);
    this.struct.hidden.forEach((_, layer) => {
      const wrap = document.createElement('div');
      wrap.className = 'pg-step';
      wrap.setAttribute('role', 'group');
      wrap.setAttribute('aria-label', `Hidden layer ${layer + 1}`);
      const dec = document.createElement('button');
      dec.type = 'button';
      dec.className = 'pg-sbtn';
      dec.textContent = '−';
      dec.setAttribute('aria-label', `Remove a neuron from hidden layer ${layer + 1}`);
      dec.addEventListener('click', () => this.hooks.onNeurons(layer, -1));
      const inc = document.createElement('button');
      inc.type = 'button';
      inc.className = 'pg-sbtn';
      inc.textContent = '+';
      inc.setAttribute('aria-label', `Add a neuron to hidden layer ${layer + 1}`);
      inc.addEventListener('click', () => this.hooks.onNeurons(layer, 1));
      const count = document.createElement('span');
      count.className = 'pg-scount num';
      wrap.append(dec, count, inc);
      this.head.append(wrap);
      this.steppers.push({ wrap, dec, inc, count });
    });
    const titleOut = document.createElement('span');
    titleOut.className = 'pg-coltitle';
    titleOut.textContent = 'Output';
    this.head.append(titleOut);
  }

  private updateSteppers(): void {
    this.steppers.forEach((s, layer) => {
      const n = this.struct.hidden[layer];
      s.count.textContent = String(n);
      s.dec.disabled = n <= 1;
      s.inc.disabled = n >= MAX_NEURONS;
    });
  }

  /** Compute node positions and rebuild the SVG. */
  private build(): void {
    const { inputLabels, hidden } = this.struct;
    const counts = [inputLabels.length, ...hidden, 1];
    const cols = counts.length;
    this.dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.W = Math.max(this.scroll.clientWidth, this.minWidth());
    const rows = Math.max(MIN_ROWS, ...counts);
    this.H = HEAD + rows * PITCH + 4;
    const step = (this.W - LEFT - RIGHT - NODE) / (cols - 1);

    this.inner.style.width = `${this.W}px`;
    this.inner.style.height = `${this.H}px`;
    this.svg.setAttribute('width', String(this.W));
    this.svg.setAttribute('height', String(this.H));
    this.svg.setAttribute('viewBox', `0 0 ${this.W} ${this.H}`);
    this.heat.style.width = `${this.W}px`;
    this.heat.style.height = `${this.H}px`;
    this.heat.width = Math.round(this.W * this.dpr);
    this.heat.height = Math.round(this.H * this.dpr);

    this.nodes = counts.map((m, col) =>
      Array.from({ length: m }, (_, idx) => ({
        col,
        idx,
        x: LEFT + col * step,
        y: HEAD + ((rows - m) * PITCH) / 2 + idx * PITCH + (PITCH - NODE) / 2,
      })),
    );

    // Header items sit above their column.
    const heads = Array.from(this.head.children) as HTMLElement[];
    heads.forEach((h, col) => {
      const cx = this.nodes[col][0].x + NODE / 2;
      h.style.left = `${cx}px`;
    });

    this.svg.replaceChildren();
    const gLinks = svgEl('g', { class: 'pg-links' });
    this.links = [];
    this.linkRange = [];
    for (let c = 0; c < cols - 1; c++) {
      const start = this.links.length;
      for (let j = 0; j < counts[c + 1]; j++) {
        for (let i = 0; i < counts[c]; i++) {
          const a = this.nodes[c][i];
          const b = this.nodes[c + 1][j];
          const x1 = a.x + NODE;
          const y1 = a.y + NODE / 2;
          const x2 = b.x;
          const y2 = b.y + NODE / 2;
          const xm = (x1 + x2) / 2;
          const d = `M${x1} ${y1}C${xm} ${y1} ${xm} ${y2} ${x2} ${y2}`;
          const path = svgEl('path', { class: 'pg-link', d });
          gLinks.append(path);
          this.links.push({ col: c, i, j, x1, y1, x2, y2, d, el: path, style: '' });
        }
      }
      this.linkRange.push([start, this.links.length]);
    }
    this.hot = svgEl('path', { class: 'pg-hot', d: '' });
    this.hot.style.display = 'none';
    const gNodes = svgEl('g', { class: 'pg-nodes' });
    this.frames = this.nodes.map((col) =>
      col.map((n) => {
        const r = svgEl('rect', { class: 'pg-node', x: String(n.x + 0.5), y: String(n.y + 0.5), width: String(NODE - 1), height: String(NODE - 1), rx: '5' });
        gNodes.append(r);
        return r;
      }),
    );
    inputLabels.forEach((label, i) => {
      const n = this.nodes[0][i];
      const t = svgEl('text', { class: 'pg-nlabel', x: String(n.x - 6), y: String(n.y + NODE / 2 + 3.5), 'text-anchor': 'end' });
      t.textContent = label;
      gNodes.append(t);
    });
    this.svg.append(gLinks, this.hot, gNodes);
    for (const l of this.links) l.style = '';
    if (this.net) this.applyLinkStyles();
  }

  /** Redraw weights and neuron heatmaps. `caps[l]` holds layer l outputs on a TILE x TILE grid. */
  update(net: Network, caps: Float64Array[], pal: Palette): void {
    this.net = net;
    this.caps = caps;
    this.pal = pal;
    this.applyLinkStyles();
    this.drawTiles();
  }

  /** Theme changed: redraw the canvas with new colours. Links follow CSS variables on their own. */
  setPalette(pal: Palette): void {
    this.pal = pal;
    this.drawTiles();
  }

  private applyLinkStyles(): void {
    const net = this.net;
    if (!net) return;
    for (const L of this.links) {
      const w = net.W[L.col][L.j * net.sizes[L.col] + L.i];
      const finite = Number.isFinite(w);
      const st = linkStyle(finite ? w : 0);
      const key = `${w >= 0 ? 'p' : 'n'}${st.width.toFixed(2)}${st.opacity.toFixed(2)}`;
      if (key === L.style) continue;
      L.style = key;
      L.el.setAttribute('class', w >= 0 ? 'pg-link p' : 'pg-link n');
      L.el.setAttribute('stroke-width', st.width.toFixed(2));
      L.el.setAttribute('stroke-opacity', st.opacity.toFixed(2));
    }
  }

  private drawTiles(): void {
    const { net, caps, pal, ctx } = this;
    if (!net || !caps || !pal) return;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.W, this.H);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const data = this.tileImg.data;
    const last = net.layers;
    for (let c = 0; c < this.nodes.length; c++) {
      const cap = caps[c];
      const m = net.sizes[c];
      if (!cap) continue;
      for (let i = 0; i < this.nodes[c].length; i++) {
        for (let p = 0; p < TILE * TILE; p++) {
          let v = cap[p * m + i];
          // The output neuron gives P(class A): show 0.5 as neutral, like the main heatmap.
          if (c === last) v = 2 * v - 1;
          signedColor(v, pal, this.tmp, 0.85);
          data[4 * p] = this.tmp[0];
          data[4 * p + 1] = this.tmp[1];
          data[4 * p + 2] = this.tmp[2];
          data[4 * p + 3] = 255;
        }
        this.tileCtx.putImageData(this.tileImg, 0, 0);
        const n = this.nodes[c][i];
        ctx.save();
        roundRect(ctx, n.x, n.y, NODE, NODE, 5);
        ctx.clip();
        ctx.drawImage(this.tile, n.x, n.y, NODE, NODE);
        ctx.restore();
      }
    }
  }

  /* ----------------------------------------------------------------- hover */

  private nodeName(col: number, idx: number): string {
    if (col === 0) return this.struct.inputLabels[idx];
    if (col === this.nodes.length - 1) return 'Output neuron';
    return `Layer ${col}, neuron ${idx + 1}`;
  }

  private onMove(e: PointerEvent): void {
    const net = this.net;
    if (!net) return;
    const r = this.svg.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;

    // Neurons first: they sit on top of the links.
    for (const col of this.nodes) {
      for (const n of col) {
        if (px >= n.x - 2 && px <= n.x + NODE + 2 && py >= n.y - 2 && py <= n.y + NODE + 2) {
          this.hideHot();
          this.frames.forEach((f) => f.forEach((x) => x.classList.remove('on')));
          this.frames[n.col][n.idx].classList.add('on');
          if (n.col === 0) this.showTip(px, py, this.nodeName(0, n.idx), 'input feature');
          else this.showTip(px, py, this.nodeName(n.col, n.idx), `bias ${signed(net.B[n.col - 1][n.idx])}`);
          return;
        }
      }
    }
    this.frames.forEach((f) => f.forEach((x) => x.classList.remove('on')));

    // Links: between two columns, find the link whose curve passes closest to the pointer.
    for (let c = 0; c < this.nodes.length - 1; c++) {
      const left = this.nodes[c][0].x + NODE;
      const right = this.nodes[c + 1][0].x;
      if (px < left || px > right) continue;
      const [from, to] = this.linkRange[c];
      let best: LinkGeo | null = null;
      let bestDist = Infinity;
      for (let k = from; k < to; k++) {
        const L = this.links[k];
        const s = (px - L.x1) / (L.x2 - L.x1);
        // Invert x(t) = 1.5t - 1.5t^2 + t^3 on [0, 1] by bisection.
        let lo = 0;
        let hi = 1;
        for (let it = 0; it < 14; it++) {
          const t = (lo + hi) / 2;
          if (1.5 * t - 1.5 * t * t + t * t * t < s) lo = t;
          else hi = t;
        }
        const t = (lo + hi) / 2;
        const y = L.y1 + (L.y2 - L.y1) * (3 * t * t - 2 * t * t * t);
        const dist = Math.abs(py - y);
        if (dist < bestDist) {
          bestDist = dist;
          best = L;
        }
      }
      if (best && bestDist <= 7) {
        const w = net.W[best.col][best.j * net.sizes[best.col] + best.i];
        this.showHot(best, w);
        this.showTip(px, py, `${this.nodeName(best.col, best.i)} → ${this.nodeName(best.col + 1, best.j)}`, `weight ${signed(w)}`);
        return;
      }
    }
    this.hideTip();
  }

  private showHot(L: LinkGeo, w: number): void {
    if (!this.hot) return;
    const st = linkStyle(w);
    this.hot.setAttribute('d', L.d);
    this.hot.setAttribute('class', w >= 0 ? 'pg-hot p' : 'pg-hot n');
    this.hot.setAttribute('stroke-width', (st.width + 2.5).toFixed(2));
    this.hot.style.display = '';
  }

  private hideHot(): void {
    if (this.hot) this.hot.style.display = 'none';
  }

  private showTip(px: number, py: number, title: string, detail: string): void {
    const tip = this.tip;
    tip.replaceChildren();
    const a = document.createElement('span');
    a.className = 'pg-tip-title';
    a.textContent = title;
    const b = document.createElement('b');
    b.className = 'pg-tip-val num';
    b.textContent = detail;
    tip.append(a, b);
    tip.hidden = false;
    const w = tip.offsetWidth;
    const x = Math.min(Math.max(px + 12, 2), Math.max(2, this.W - w - 2));
    const y = py > 56 ? py - 50 : py + 16;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  private hideTip(): void {
    this.tip.hidden = true;
    this.hideHot();
    this.frames.forEach((f) => f.forEach((x) => x.classList.remove('on')));
  }
}
