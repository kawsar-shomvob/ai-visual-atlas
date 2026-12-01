import { DOMAIN } from './logic';
import { signedColor, type Palette, type RGB } from './colors';

export interface HeatmapPoints {
  /** x1, x2 pairs. */
  xs: Float64Array;
  /** 1 = class A, 0 = class B. */
  ys: Float64Array;
  train: Int32Array;
  test: Int32Array;
}

/** How far the field colour moves from the surface towards the class colour at full certainty. */
const FIELD_STRENGTH = 0.55;

/** Margins around the plot square, in CSS pixels. They hold the axis labels. */
const PAD = { l: 26, r: 8, t: 8, b: 22 };

/** Canvas heatmap of P(class A) over the plane, with the data points on top. */
export class Heatmap {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly off = document.createElement('canvas');
  private readonly offCtx: CanvasRenderingContext2D;
  private img: ImageData | null = null;
  private w = 0;
  private h = 0;
  private dpr = 1;
  private readonly tmp: RGB = [0, 0, 0];

  constructor(readonly canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d');
    const offCtx = this.off.getContext('2d');
    if (!ctx || !offCtx) throw new Error('Canvas 2D is not available');
    this.ctx = ctx;
    this.offCtx = offCtx;
  }

  /** Match the canvas bitmap to its CSS size and the device pixel ratio. Returns true if it changed. */
  resize(): boolean {
    const r = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const w = Math.max(1, Math.round(r.width));
    const h = Math.max(1, Math.round(r.height));
    if (w === this.w && h === this.h && dpr === this.dpr) return false;
    this.w = w;
    this.h = h;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    return true;
  }

  /** Plot square in CSS pixels. */
  private plot() {
    const size = Math.max(10, Math.min(this.w - PAD.l - PAD.r, this.h - PAD.t - PAD.b));
    return { x: PAD.l, y: PAD.t, w: size, h: size };
  }

  draw(prob: Float64Array, n: number, pts: HeatmapPoints, pal: Palette): void {
    if (this.w === 0) this.resize();
    const { ctx, w, h, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const P = this.plot();

    // 1. Probability field, drawn small and scaled up so the edges stay soft.
    if (!this.img || this.img.width !== n) {
      this.off.width = n;
      this.off.height = n;
      this.img = this.offCtx.createImageData(n, n);
    }
    const data = this.img.data;
    const c = this.tmp;
    for (let i = 0; i < n * n; i++) {
      const p = prob[i];
      // p in [0, 1] maps to [-1, 1]: 0.5 is the boundary, where the colour fades to the surface.
      signedColor(Number.isFinite(p) ? 2 * p - 1 : 0, pal, c, FIELD_STRENGTH);
      data[4 * i] = c[0];
      data[4 * i + 1] = c[1];
      data[4 * i + 2] = c[2];
      data[4 * i + 3] = 255;
    }
    this.offCtx.putImageData(this.img, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(P.x, P.y, P.w, P.h);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.off, P.x, P.y, P.w, P.h);

    // 2. Axes through the origin.
    ctx.strokeStyle = pal.ruleStrongCss;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(P.x + P.w / 2, P.y);
    ctx.lineTo(P.x + P.w / 2, P.y + P.h);
    ctx.moveTo(P.x, P.y + P.h / 2);
    ctx.lineTo(P.x + P.w, P.y + P.h / 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. The p = 0.5 contour: the decision boundary itself.
    ctx.strokeStyle = pal.inkCss;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    const sx = P.w / n;
    const sy = P.h / n;
    contour(prob, n, 0.5, (x1, y1, x2, y2) => {
      ctx.moveTo(P.x + (x1 + 0.5) * sx, P.y + (y1 + 0.5) * sy);
      ctx.lineTo(P.x + (x2 + 0.5) * sx, P.y + (y2 + 0.5) * sy);
    });
    ctx.stroke();
    ctx.globalAlpha = 1;

    // 4. Points. Test points are rings, training points are filled.
    const toX = (x1: number) => P.x + ((x1 + DOMAIN) / (2 * DOMAIN)) * P.w;
    const toY = (x2: number) => P.y + ((DOMAIN - x2) / (2 * DOMAIN)) * P.h;
    ctx.lineWidth = 1.75;
    for (let k = 0; k < pts.test.length; k++) {
      const i = pts.test[k];
      ctx.beginPath();
      ctx.arc(toX(pts.xs[2 * i]), toY(pts.xs[2 * i + 1]), 3.6, 0, Math.PI * 2);
      ctx.fillStyle = pal.surfaceCss;
      ctx.fill();
      ctx.strokeStyle = pts.ys[i] === 1 ? pal.posCss : pal.negCss;
      ctx.stroke();
    }
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = pal.surfaceCss;
    for (let k = 0; k < pts.train.length; k++) {
      const i = pts.train[k];
      ctx.beginPath();
      ctx.arc(toX(pts.xs[2 * i]), toY(pts.xs[2 * i + 1]), 3.4, 0, Math.PI * 2);
      ctx.fillStyle = pts.ys[i] === 1 ? pal.posCss : pal.negCss;
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();

    // 5. Frame and tick labels.
    ctx.strokeStyle = pal.ruleStrongCss;
    ctx.lineWidth = 1;
    ctx.strokeRect(P.x + 0.5, P.y + 0.5, P.w - 1, P.h - 1);
    ctx.fillStyle = pal.ink3Css;
    ctx.font = '10px "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace';
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText(`−${DOMAIN}`, P.x, P.y + P.h + 5);
    ctx.textAlign = 'center';
    ctx.fillText('0', P.x + P.w / 2, P.y + P.h + 5);
    ctx.textAlign = 'right';
    ctx.fillText(String(DOMAIN), P.x + P.w, P.y + P.h + 5);
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    ctx.fillText(String(DOMAIN), P.x - 5, P.y + 5);
    ctx.fillText('0', P.x - 5, P.y + P.h / 2);
    ctx.fillText(`−${DOMAIN}`, P.x - 5, P.y + P.h - 5);
  }
}

/**
 * Marching squares on the sample grid. Calls emit(x1, y1, x2, y2) for each line segment in
 * grid coordinates (sample centres at integers). Ambiguous saddle cells use a fixed pairing.
 */
export function contour(p: Float64Array, n: number, level: number, emit: (x1: number, y1: number, x2: number, y2: number) => void): void {
  const t = (u: number, v: number) => (level - u) / (v - u);
  for (let r = 0; r < n - 1; r++) {
    for (let c = 0; c < n - 1; c++) {
      const a = p[r * n + c];
      const b = p[r * n + c + 1];
      const d = p[(r + 1) * n + c + 1];
      const e = p[(r + 1) * n + c];
      const idx = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (d > level ? 2 : 0) | (e > level ? 1 : 0);
      if (idx === 0 || idx === 15) continue;
      const topX = c + t(a, b), topY = r;
      const rightX = c + 1, rightY = r + t(b, d);
      const botX = c + t(e, d), botY = r + 1;
      const leftX = c, leftY = r + t(a, e);
      switch (idx) {
        case 1: case 14: emit(leftX, leftY, botX, botY); break;
        case 2: case 13: emit(botX, botY, rightX, rightY); break;
        case 3: case 12: emit(leftX, leftY, rightX, rightY); break;
        case 4: case 11: emit(topX, topY, rightX, rightY); break;
        case 6: case 9: emit(topX, topY, botX, botY); break;
        case 7: case 8: emit(topX, topY, leftX, leftY); break;
        case 5: emit(topX, topY, leftX, leftY); emit(botX, botY, rightX, rightY); break;
        case 10: emit(topX, topY, rightX, rightY); emit(leftX, leftY, botX, botY); break;
      }
    }
  }
}
