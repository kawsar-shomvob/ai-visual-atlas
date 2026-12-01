import {
  mulberry32,
  sampleMean,
  sourceMoments,
  sourcePdf,
  sourceDomain,
  histogram,
  meanSd,
  normalPdf,
  SOURCE_LABELS,
  type SourceId,
  type SourceSpec,
} from './logic';
import { Plot, ticks, linear, pathOf, int, fx, need, niceCeil, frameThrottle } from './charts';

/** Draws per animation frame while sampling. About 10 ms of work. */
const DRAWS_PER_FRAME = 240_000;

const tickText = (v: number): string => String(+v.toFixed(3));

export function initClt(root: HTMLElement): void {
  const srcBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-clt-src]')];
  const pField = need(root, '[data-clt-pfield]');
  const pInput = need<HTMLInputElement>(root, '[data-clt-p]');
  const pOut = need<HTMLOutputElement>(root, '[data-clt-pout]');
  const nInput = need<HTMLInputElement>(root, '[data-clt-n]');
  const nOut = need<HTMLOutputElement>(root, '[data-clt-nout]');
  const mInput = need<HTMLInputElement>(root, '[data-clt-m]');
  const mOut = need<HTMLOutputElement>(root, '[data-clt-mout]');
  const live = need(root, '[data-clt-live]');
  const histHost = need(root, '[data-clt-hist]');
  const out = (k: string) => need(root, `[data-clt-out="${k}"]`);

  let id: SourceId = 'uniform';
  let seed = 1;
  let means = new Float64Array(0);
  /** The source and sample size that `means` was drawn with. */
  let computed: { spec: SourceSpec; n: number } = { spec: { id }, n: 1 };
  let job = 0;

  const spec = (): SourceSpec => ({ id, p: Number(pInput.value) });
  const sampleSize = () => Number(nInput.value);

  /* ---------- histogram of sample means + normal curve ---------- */
  const hist = new Plot(
    histHost,
    { aspect: 1.8, minH: 250, maxH: 400, label: 'Histogram of sample means' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const m = { t: 14, r: 14, b: 40, l: 54 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const s = computed.spec;
      const id = s.id;
      const n = computed.n;
      const mom = sourceMoments(s);
      const se = mom.sd / Math.sqrt(n);
      let g = '';
      if (means.length === 0) return g;

      // x range: mu ± 4 se, kept inside the support and the data
      let lo = mom.mean - 4 * se;
      let hi = mom.mean + 4 * se;
      let dMin = Infinity;
      let dMax = -Infinity;
      for (let i = 0; i < means.length; i++) {
        if (means[i] < dMin) dMin = means[i];
        if (means[i] > dMax) dMax = means[i];
      }
      const pad = 0.03 * (dMax - dMin || 1);
      if (id !== 'bimodal') lo = Math.max(lo, 0);
      if (id === 'uniform' || id === 'bernoulli') hi = Math.min(hi, 1);
      lo = Math.max(lo, dMin - pad);
      hi = Math.min(hi, dMax + pad);
      let bins = 40;
      if (id === 'bernoulli' && n <= 40) {
        lo = -0.5 / n;
        hi = 1 + 0.5 / n;
        bins = n + 1;
      }
      if (!(hi > lo)) {
        lo -= 0.5;
        hi += 0.5;
      }
      const h = histogram(means, lo, hi, bins);
      const curve: [number, number][] = [];
      let pmax = 0;
      const K = 180;
      for (let i = 0; i <= K; i++) {
        const x = lo + ((hi - lo) * i) / K;
        const y = normalPdf(x, mom.mean, se);
        pmax = Math.max(pmax, y);
        curve.push([x, y]);
      }
      const ymax = niceCeil(Math.max(pmax, ...h.density) * 1.08, 4);
      const sx = linear(lo, hi, m.l, m.l + iw);
      const sy = linear(0, ymax, m.t + ih, m.t);

      for (const v of ticks(0, ymax, 4)) {
        g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>`;
        g += `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" class="ax">${tickText(v)}</text>`;
      }
      for (const v of ticks(lo, hi, W < 480 ? 4 : 7)) {
        g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="tick"/>`;
        g += `<text x="${sx(v)}" y="${m.t + ih + 17}" text-anchor="middle" class="ax">${tickText(v)}</text>`;
      }
      g += `<text x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle" class="axt">Sample mean</text>`;
      g += `<text transform="translate(12 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">Density</text>`;

      const bw = iw / bins;
      h.density.forEach((d, i) => {
        const top = sy(d);
        g += `<rect x="${m.l + i * bw + 0.5}" y="${top}" width="${Math.max(0.5, bw - 1)}" height="${Math.max(0, m.t + ih - top)}" class="bar-pos"/>`;
      });
      g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" class="baseline"/>`;
      g += `<path d="${pathOf(curve.map(([x, y]) => [sx(x), sy(y)]))}" class="theory"/>`;
      g += `<line x1="${sx(mom.mean)}" x2="${sx(mom.mean)}" y1="${m.t}" y2="${m.t + ih}" class="mean-line"/>`;
      return g;
    },
  );

  /* ---------- source distribution ---------- */
  const source = new Plot(
    need(root, '[data-clt-source]'),
    { aspect: 2.5, minH: 110, maxH: 150, label: 'Source distribution' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const m = { t: 8, r: 10, b: 24, l: 10 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const s = spec();
      const [d0, d1] = sourceDomain(s);
      const sx = linear(d0, d1, m.l, m.l + iw);
      const mom = sourceMoments(s);
      let g = '';
      if (id === 'bernoulli') {
        const pr = s.p ?? 0.3;
        const sy = linear(0, 1, m.t + ih, m.t);
        for (const [x, v, name] of [[0, 1 - pr, '0'], [1, pr, '1']] as [number, number, string][]) {
          const bw = Math.min(iw * 0.16, 56);
          g += `<rect x="${sx(x) - bw / 2}" y="${sy(v)}" width="${bw}" height="${m.t + ih - sy(v)}" class="bar-dim" rx="2"/>`;
          g += `<text x="${sx(x)}" y="${sy(v) - 4}" text-anchor="middle" class="val-label">${fx(v, 2)}</text>`;
          g += `<text x="${sx(x)}" y="${H - 6}" text-anchor="middle" class="ax">${name}</text>`;
        }
      } else {
        const K = 160;
        const pts: [number, number][] = [];
        let ymax = 0;
        for (let i = 0; i <= K; i++) {
          const x = d0 + ((d1 - d0) * i) / K;
          const y = sourcePdf(s, x);
          ymax = Math.max(ymax, y);
          pts.push([x, y]);
        }
        const sy = linear(0, ymax * 1.12, m.t + ih, m.t);
        const px: [number, number][] = pts.map(([x, y]) => [sx(x), sy(y)]);
        g += `<path d="M${sx(pts[0][0])} ${sy(0)}${pathOf(px).replace('M', 'L')}L${sx(pts[K][0])} ${sy(0)}Z" class="area-dim"/>`;
        g += `<path d="${pathOf(px)}" class="outline"/>`;
        for (const v of ticks(Math.max(0, d0), d1, 4)) g += `<text x="${sx(v)}" y="${H - 6}" text-anchor="middle" class="ax">${tickText(v)}</text>`;
      }
      g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" class="baseline"/>`;
      g += `<line x1="${sx(mom.mean)}" x2="${sx(mom.mean)}" y1="${m.t}" y2="${m.t + ih}" class="mean-line"/>`;
      return g;
    },
  );

  /* ---------- readouts ---------- */
  function readouts(done: boolean): void {
    const s = spec();
    const n = sampleSize();
    const mom = sourceMoments(s);
    out('mu').textContent = fx(mom.mean, 3);
    out('sigma').textContent = fx(mom.sd, 3);
    out('seed').textContent = String(seed);
    nOut.textContent = String(n);
    mOut.textContent = int(Number(mInput.value));
    pOut.textContent = Number(pInput.value).toFixed(2);
    if (!done || means.length === 0) return;
    const obs = meanSd(means);
    out('mean-obs').textContent = fx(obs.mean, 4);
    out('mean-th').textContent = fx(mom.mean, 4);
    out('sd-obs').textContent = fx(obs.sd, 4);
    out('sd-th').textContent = fx(mom.sd / Math.sqrt(n), 4);
    const label = `${SOURCE_LABELS[id]} source, n = ${n}, ${int(means.length)} samples`;
    hist.setLabel(`Histogram of sample means. ${label}. Mean ${fx(obs.mean, 3)}, standard deviation ${fx(obs.sd, 3)}. Theory: mean ${fx(mom.mean, 3)}, standard deviation ${fx(mom.sd / Math.sqrt(n), 3)}.`);
    source.setLabel(`Source distribution: ${SOURCE_LABELS[id]}. Mean ${fx(mom.mean, 3)}, standard deviation ${fx(mom.sd, 3)}.`);
    live.textContent = `${label}. Mean of the means ${fx(obs.mean, 3)}, theory ${fx(mom.mean, 3)}. Standard deviation of the means ${fx(obs.sd, 3)}, theory ${fx(mom.sd / Math.sqrt(n), 3)}.`;
  }

  /* ---------- sampling, in chunks so a frame never takes long ---------- */
  function recompute(): void {
    const mine = ++job;
    const s = spec();
    const n = sampleSize();
    const total = Number(mInput.value);
    const rng = mulberry32(seed);
    const buf = new Float64Array(total);
    const perChunk = Math.max(20, Math.floor(DRAWS_PER_FRAME / n));
    let done = 0;
    histHost.setAttribute('aria-busy', 'true');
    readouts(false);
    const step = () => {
      if (mine !== job) return;
      const end = Math.min(total, done + perChunk);
      for (; done < end; done++) buf[done] = sampleMean(s, n, rng);
      if (done < total) {
        requestAnimationFrame(step);
        return;
      }
      means = buf;
      computed = { spec: s, n };
      histHost.removeAttribute('aria-busy');
      readouts(true);
      hist.redraw();
      source.redraw();
    };
    step();
  }
  const schedule = frameThrottle(recompute);

  /* ---------- controls ---------- */
  srcBtns.forEach((b) =>
    b.addEventListener('click', () => {
      id = b.dataset.cltSrc as SourceId;
      srcBtns.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      pField.hidden = id !== 'bernoulli';
      source.redraw();
      schedule();
    }),
  );
  for (const el of [pInput, nInput, mInput]) {
    el.addEventListener('input', () => {
      readouts(false);
      schedule();
    });
  }
  pInput.addEventListener('input', () => source.redraw());
  need(root, '[data-clt-resample]').addEventListener('click', () => {
    seed += 1;
    schedule();
  });

  recompute();
}
