import { ols, sseFor, makePreset, mean, type Pt, type PresetName } from './logic';
import { Plot, ticks, linear, fx, need, svgPoint, clamp } from './charts';

const MAX_POINTS = 30;
const BOX = 10;

interface Handle {
  x: number;
  y: number;
}

const eq = (slope: number, intercept: number) =>
  `y = ${slope < 0 ? '−' : ''}${fx(Math.abs(slope), 2)}x ${intercept < 0 ? '−' : '+'} ${fx(Math.abs(intercept), 2)}`;

export function initOls(root: HTMLElement): void {
  const presetBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-ols-preset]')];
  const squaresBox = need<HTMLInputElement>(root, '[data-ols-squares]');
  const mineBox = need<HTMLInputElement>(root, '[data-ols-mine]');
  const mineBlock = need(root, '[data-ols-myblock]');
  const live = need(root, '[data-ols-live]');
  const msg = need(root, '[data-ols-msg]');
  const sqCaption = need(root, '[data-ols-sqcap]');
  const out = (k: string) => need(root, `[data-ols-out="${k}"]`);
  const barBest = need(root, '[data-ols-bar="best"]');
  const barMine = need(root, '[data-ols-bar="mine"]');

  const HINT = 'Drag a point to move it. Click empty space to add one. Double-tap or double-click a point, or press Delete on it, to remove it.';
  let pts: Pt[] = makePreset('noisy', 1);
  const presetSeed: Record<string, number> = { noisy: 1, outlier: 0, none: 0 };
  let a: Handle = { x: 1.5, y: 5 };
  let b: Handle = { x: 8.5, y: 5 };
  let drag: { kind: 'pt'; i: number } | { kind: 'h'; which: 'a' | 'b' } | null = null;
  let tap: { id: number; x: number; y: number } | null = null;
  /** Where the current drag began, and the last tap on a point. Two quick taps on one point delete it. */
  let downAt: { x: number; y: number } | null = null;
  let lastTap: { i: number; at: number } | null = null;
  let geom = { l: 0, t: 0, iw: 1, ih: 1 };

  const flatLine = () => {
    const y = pts.length ? mean(pts.map((p) => p.y)) : 5;
    a = { x: 1.5, y: clamp(y, 0, BOX) };
    b = { x: 8.5, y: clamp(y, 0, BOX) };
  };
  flatLine();

  const mySlope = () => (b.y - a.y) / (b.x - a.x);
  const myIntercept = () => a.y - mySlope() * a.x;

  /* ---------- chart ---------- */
  const plot = new Plot(
    need(root, '[data-ols-plot]'),
    { aspect: 1.45, minH: 270, maxH: 460, label: 'Scatter plot with least-squares line' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const m = { t: 12, r: 14, b: 34, l: 38 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      geom = { l: m.l, t: m.t, iw, ih };
      const sx = linear(0, BOX, m.l, m.l + iw);
      const sy = linear(0, BOX, m.t + ih, m.t);
      const ky = ih / BOX;
      const fit = ols(pts);
      const showMine = mineBox.checked;
      let g = `<defs><clipPath id="ols-clip"><rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}"/></clipPath></defs>`;
      for (const v of ticks(0, BOX, 5)) {
        g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>`;
        g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${m.t}" y2="${m.t + ih}" class="grid"/>`;
        g += `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" class="ax">${v}</text>`;
        g += `<text x="${sx(v)}" y="${m.t + ih + 17}" text-anchor="middle" class="ax">${v}</text>`;
      }
      g += `<text x="${m.l + iw / 2}" y="${H - 5}" text-anchor="middle" class="axt">x</text>`;
      g += `<text transform="translate(11 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">y</text>`;
      g += `<rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" class="frame"/>`;
      g += `<g clip-path="url(#ols-clip)">`;

      // squared errors for the line in focus
      const ref = showMine ? { slope: mySlope(), intercept: myIntercept() } : fit;
      if (squaresBox.checked && ref) {
        for (const pt of pts) {
          const yhat = ref.slope * pt.x + ref.intercept;
          const r = pt.y - yhat;
          const side = Math.abs(r) * ky;
          if (side < 0.5) continue;
          const px = sx(pt.x);
          const x0 = px + side > m.l + iw ? px - side : px;
          const y0 = Math.min(sy(pt.y), sy(yhat));
          g += `<rect x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${side.toFixed(1)}" height="${side.toFixed(1)}" class="${r >= 0 ? 'sq-pos' : 'sq-neg'}"/>`;
        }
      }
      if (fit) g += `<line x1="${sx(0)}" x2="${sx(BOX)}" y1="${sy(fit.intercept)}" y2="${sy(fit.slope * BOX + fit.intercept)}" class="fit-line"/>`;
      if (showMine) g += `<line x1="${sx(0)}" x2="${sx(BOX)}" y1="${sy(myIntercept())}" y2="${sy(mySlope() * BOX + myIntercept())}" class="my-line"/>`;
      g += `</g>`;

      pts.forEach((pt, i) => {
        g += `<g class="pt" data-pt="${i}" data-key="p${i}" tabindex="0" role="button" aria-label="Point ${i + 1}: x ${fx(pt.x, 1)}, y ${fx(pt.y, 1)}. Arrow keys move it. Delete removes it.">`;
        g += `<circle cx="${sx(pt.x).toFixed(1)}" cy="${sy(pt.y).toFixed(1)}" r="15" class="hit"/>`;
        g += `<circle cx="${sx(pt.x).toFixed(1)}" cy="${sy(pt.y).toFixed(1)}" r="6" class="dot"/></g>`;
      });
      if (showMine) {
        for (const [key, h, name] of [['ha', a, 'left'], ['hb', b, 'right']] as const) {
          g += `<g class="handle" data-h="${key === 'ha' ? 'a' : 'b'}" data-key="${key}" tabindex="0" role="slider" aria-label="My line, ${name} handle at x ${fx(h.x, 1)}, y ${fx(h.y, 1)}. Arrow keys move it." aria-valuetext="x ${fx(h.x, 1)}, y ${fx(h.y, 1)}">`;
          g += `<circle cx="${sx(h.x).toFixed(1)}" cy="${sy(h.y).toFixed(1)}" r="17" class="hit"/>`;
          g += `<circle cx="${sx(h.x).toFixed(1)}" cy="${sy(h.y).toFixed(1)}" r="8" class="knob"/></g>`;
        }
      }
      return g;
    },
  );

  /* ---------- readouts ---------- */
  function readouts(announce: boolean): void {
    const fit = ols(pts);
    const showMine = mineBox.checked;
    out('npts').textContent = `${pts.length} of ${MAX_POINTS}`;
    mineBlock.hidden = !showMine;
    sqCaption.textContent = squaresBox.checked ? (showMine ? 'Squares show the errors of my line.' : 'Squares show the errors of the best-fit line.') : '';
    let best = NaN;
    if (fit) {
      best = fit.sse;
      out('eq').textContent = eq(fit.slope, fit.intercept);
      out('slope').textContent = fx(fit.slope, 3);
      out('intercept').textContent = fx(fit.intercept, 3);
      out('sse').textContent = fx(fit.sse, 3);
      out('r2').textContent = Number.isNaN(fit.r2) ? 'n/a' : fx(fit.r2, 3);
    } else {
      for (const k of ['eq', 'slope', 'intercept', 'sse', 'r2']) out(k).textContent = '–';
    }
    let mine = NaN;
    if (showMine) {
      mine = sseFor(pts, mySlope(), myIntercept());
      out('my-eq').textContent = eq(mySlope(), myIntercept());
      out('my-sse').textContent = fx(mine, 3);
      out('ratio').textContent = fit && best > 1e-9 ? `${(mine / best).toFixed(2)}×` : fit ? 'best is 0' : '–';
    }
    const scale = Math.max(best || 0, mine || 0, 1e-9);
    barBest.style.width = Number.isFinite(best) ? `${(100 * best) / scale}%` : '0%';
    barMine.style.width = Number.isFinite(mine) ? `${(100 * mine) / scale}%` : '0%';
    barBest.closest<HTMLElement>('.sse-row')!.hidden = !fit;
    barMine.closest<HTMLElement>('.sse-row')!.hidden = !showMine;
    if (!fit) msg.textContent = pts.length < 2 ? 'Add at least two points to fit a line.' : 'All points share one x value, so no line fits. Move a point sideways.';
    else if (!msg.dataset.sticky) msg.textContent = HINT;
    plot.setLabel(`Scatter plot with ${pts.length} points.${fit ? ` Best-fit line ${eq(fit.slope, fit.intercept)}, SSE ${fx(fit.sse, 2)}, R squared ${Number.isNaN(fit.r2) ? 'not defined' : fx(fit.r2, 2)}.` : ''}${showMine ? ` My line ${eq(mySlope(), myIntercept())}, SSE ${fx(mine, 2)}.` : ''}`);
    if (announce) {
      live.textContent = fit
        ? `${pts.length} points. Best fit ${eq(fit.slope, fit.intercept)}. SSE ${fx(fit.sse, 2)}. R squared ${Number.isNaN(fit.r2) ? 'not defined' : fx(fit.r2, 2)}.${showMine ? ` My line SSE ${fx(mine, 2)}.` : ''}`
        : msg.textContent ?? '';
    }
  }

  function render(announce = false): void {
    const active = document.activeElement;
    const key = active && plot.svg.contains(active) ? (active as Element).closest('[data-key]')?.getAttribute('data-key') : null;
    readouts(announce);
    plot.redraw();
    if (key) plot.svg.querySelector<SVGElement>(`[data-key="${key}"]`)?.focus({ preventScroll: true });
  }

  const flash = (text: string) => {
    msg.textContent = text;
    msg.dataset.sticky = '1';
    live.textContent = text;
    window.setTimeout(() => {
      delete msg.dataset.sticky;
      if (msg.textContent === text) msg.textContent = HINT;
    }, 3500);
  };

  /* ---------- pointer interaction ---------- */
  const toData = (e: PointerEvent) => {
    const q = svgPoint(plot.svg, e);
    return {
      x: clamp(((q.x - geom.l) / geom.iw) * BOX, 0, BOX),
      y: clamp(((geom.t + geom.ih - q.y) / geom.ih) * BOX, 0, BOX),
      inside: q.x >= geom.l && q.x <= geom.l + geom.iw && q.y >= geom.t && q.y <= geom.t + geom.ih,
    };
  };
  const round = (v: number) => Math.round(v * 100) / 100;

  function moveHandle(which: 'a' | 'b', x: number, y: number): void {
    if (which === 'a') a = { x: clamp(x, 0, b.x - 1), y };
    else b = { x: clamp(x, a.x + 1, BOX), y };
  }

  plot.svg.addEventListener('pointerdown', (e) => {
    const target = e.target as Element;
    const ptEl = target.closest('[data-pt]');
    const hEl = target.closest('[data-h]');
    if (ptEl) {
      drag = { kind: 'pt', i: Number(ptEl.getAttribute('data-pt')) };
      downAt = { x: e.clientX, y: e.clientY };
    } else if (hEl) {
      drag = { kind: 'h', which: hEl.getAttribute('data-h') as 'a' | 'b' };
    } else {
      const d = toData(e);
      if (d.inside) tap = { id: e.pointerId, x: e.clientX, y: e.clientY };
      return;
    }
    plot.svg.setPointerCapture(e.pointerId);
    e.preventDefault();
  });

  plot.svg.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const d = toData(e);
    if (drag.kind === 'pt') pts[drag.i] = { x: round(d.x), y: round(d.y) };
    else moveHandle(drag.which, d.x, d.y);
    render();
  });

  const endDrag = (e: PointerEvent) => {
    if (drag) {
      const finished = drag;
      drag = null;
      const still = downAt && e.type === 'pointerup' && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 5;
      downAt = null;
      if (finished.kind === 'pt' && still) {
        const now = performance.now();
        if (lastTap && lastTap.i === finished.i && now - lastTap.at < 400) {
          pts.splice(finished.i, 1);
          lastTap = null;
        } else lastTap = { i: finished.i, at: now };
      } else lastTap = null;
      render(true);
    }
    if (tap && tap.id === e.pointerId && e.type === 'pointerup' && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 6) {
      const d = toData(e);
      lastTap = null;
      if (pts.length >= MAX_POINTS) flash(`${MAX_POINTS} points is the limit. Remove one to add another.`);
      else {
        pts.push({ x: round(d.x), y: round(d.y) });
        render(true);
      }
    }
    tap = null;
  };
  plot.svg.addEventListener('pointerup', endDrag);
  plot.svg.addEventListener('pointercancel', endDrag);

  plot.svg.addEventListener('keydown', (e) => {
    const el = (e.target as Element).closest('[data-key]');
    if (!el) return;
    const step = e.shiftKey ? 1 : 0.1;
    let dx = 0;
    let dy = 0;
    if (e.key === 'ArrowLeft') dx = -step;
    else if (e.key === 'ArrowRight') dx = step;
    else if (e.key === 'ArrowUp') dy = step;
    else if (e.key === 'ArrowDown') dy = -step;
    else if ((e.key === 'Delete' || e.key === 'Backspace') && el.hasAttribute('data-pt')) {
      e.preventDefault();
      pts.splice(Number(el.getAttribute('data-pt')), 1);
      render(true);
      return;
    } else return;
    e.preventDefault();
    if (el.hasAttribute('data-pt')) {
      const i = Number(el.getAttribute('data-pt'));
      pts[i] = { x: round(clamp(pts[i].x + dx, 0, BOX)), y: round(clamp(pts[i].y + dy, 0, BOX)) };
    } else {
      const which = el.getAttribute('data-h') as 'a' | 'b';
      const h = which === 'a' ? a : b;
      moveHandle(which, h.x + dx, clamp(h.y + dy, 0, BOX));
    }
    render();
  });

  /* ---------- controls ---------- */
  presetBtns.forEach((btn) =>
    btn.addEventListener('click', () => {
      const name = btn.dataset.olsPreset ?? '';
      if (name === 'clear') pts = [];
      else {
        presetSeed[name] = (presetSeed[name] ?? 0) + 1;
        pts = makePreset(name as PresetName, presetSeed[name]);
      }
      flatLine();
      render(true);
    }),
  );
  squaresBox.addEventListener('change', () => render());
  mineBox.addEventListener('change', () => {
    if (mineBox.checked) flatLine();
    render(true);
  });
  need(root, '[data-ols-snap]').addEventListener('click', () => {
    const fit = ols(pts);
    if (!fit) return;
    a = { x: a.x, y: clamp(fit.slope * a.x + fit.intercept, 0, BOX) };
    b = { x: b.x, y: clamp(fit.slope * b.x + fit.intercept, 0, BOX) };
    render(true);
  });
  need(root, '[data-ols-pop]').addEventListener('click', () => {
    pts.pop();
    render(true);
  });

  render();
}
