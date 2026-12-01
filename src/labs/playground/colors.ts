/** Theme colours for canvas drawing. CSS variables are the single source of truth. */

export type RGB = [number, number, number];

export interface Palette {
  pos: RGB;
  neg: RGB;
  surface: RGB;
  posCss: string;
  negCss: string;
  surfaceCss: string;
  inkCss: string;
  ink2Css: string;
  ink3Css: string;
  ruleCss: string;
  ruleStrongCss: string;
}

let scratch: CanvasRenderingContext2D | null = null;

/** Parse any CSS colour the browser understands into 0-255 RGB. */
export function parseColor(css: string): RGB {
  const s = css.trim();
  const hex = /^#([0-9a-f]{3,8})$/i.exec(s);
  if (hex) {
    let h = hex[1];
    if (h.length === 3 || h.length === 4) h = [...h].map((c) => c + c).join('');
    if (h.length >= 6) return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const fn = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(s);
  if (fn) return [Number(fn[1]), Number(fn[2]), Number(fn[3])];
  // Anything else (color-mix, named colours): let the canvas resolve it.
  if (!scratch) {
    const c = document.createElement('canvas');
    c.width = c.height = 1;
    scratch = c.getContext('2d', { willReadFrequently: true });
  }
  if (scratch) {
    scratch.clearRect(0, 0, 1, 1);
    scratch.fillStyle = s;
    scratch.fillRect(0, 0, 1, 1);
    const d = scratch.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2]];
  }
  return [128, 128, 128];
}

export function readPalette(): Palette {
  const cs = getComputedStyle(document.documentElement);
  const v = (name: string, fallback: string) => cs.getPropertyValue(name).trim() || fallback;
  const pos = v('--pos', '#2a5bd7');
  const neg = v('--neg', '#d9791f');
  const surface = v('--surface', '#fffefb');
  return {
    pos: parseColor(pos),
    neg: parseColor(neg),
    surface: parseColor(surface),
    posCss: pos,
    negCss: neg,
    surfaceCss: surface,
    inkCss: v('--ink', '#16181c'),
    ink2Css: v('--ink-2', '#454952'),
    ink3Css: v('--ink-3', '#666b75'),
    ruleCss: v('--rule', 'rgb(22 24 28 / 0.12)'),
    ruleStrongCss: v('--rule-strong', 'rgb(22 24 28 / 0.24)'),
  };
}

/** Call `cb` whenever the page switches between light and dark. Returns an unsubscribe function. */
export function watchTheme(cb: () => void): () => void {
  const mo = new MutationObserver(cb);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  return () => mo.disconnect();
}

/**
 * Colour for a signed value in [-1, 1]: amber below zero, blue above, near the surface colour at zero.
 * Saturation grows with |v|, so values near zero look washed out.
 */
export function signedColor(v: number, pal: Palette, out: RGB, maxStrength = 0.8): RGB {
  const a = Number.isFinite(v) ? Math.min(1, Math.abs(v)) : 0;
  // Ease so the middle of the range stays calm and the extremes read clearly.
  const k = maxStrength * (a * a * (3 - 2 * a));
  const c = v >= 0 ? pal.pos : pal.neg;
  const s = pal.surface;
  out[0] = s[0] + (c[0] - s[0]) * k;
  out[1] = s[1] + (c[1] - s[1]) * k;
  out[2] = s[2] + (c[2] - s[2]) * k;
  return out;
}
