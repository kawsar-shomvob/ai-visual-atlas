import {
  mulberry32,
  betaPdf,
  betaMean,
  betaUpdate,
  credibleInterval,
  likelihoodDensity,
} from './logic';
import { Plot, ticks, linear, pathOf, int, fx, need, niceCeil } from './charts';

const PRESETS: Record<string, [number, number]> = {
  uniform: [1, 1],
  skeptical: [2, 8],
  optimistic: [8, 2],
  strong: [20, 20],
};

const num = (v: number): string => String(+v.toFixed(2));

export function initBayes(root: HTMLElement): void {
  const priorBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-bayes-prior]')];
  const aInput = need<HTMLInputElement>(root, '[data-bayes-a]');
  const bInput = need<HTMLInputElement>(root, '[data-bayes-b]');
  const pInput = need<HTMLInputElement>(root, '[data-bayes-p]');
  const pOut = need<HTMLOutputElement>(root, '[data-bayes-pout]');
  const showBox = need<HTMLInputElement>(root, '[data-bayes-show]');
  const live = need(root, '[data-bayes-live]');
  const note = need(root, '[data-bayes-note]');
  const out = (k: string) => need(root, `[data-bayes-out="${k}"]`);

  let a0 = 1;
  let b0 = 1;
  let heads = 0;
  let tails = 0;
  let seed = 1;
  let rng = mulberry32(seed);
  let recent: string[] = [];

  const trueP = () => Number(pInput.value);

  const plot = new Plot(
    need(root, '[data-bayes-plot]'),
    { aspect: 1.75, minH: 260, maxH: 420, label: 'Prior, likelihood and posterior for the probability of heads' },
    (pl) => {
      const W = pl.width;
      const H = pl.height;
      const m = { t: 16, r: 14, b: 40, l: 54 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const post = betaUpdate(a0, b0, heads, tails);
      const [lo, hi] = credibleInterval(post.alpha, post.beta);
      const K = 400;
      const xs: number[] = [];
      const prior: number[] = [];
      const lik: number[] = [];
      const pos: number[] = [];
      let top = 0;
      for (let i = 0; i <= K; i++) {
        const x = 0.0025 + (0.995 * i) / K;
        xs.push(x);
        prior.push(betaPdf(x, a0, b0));
        lik.push(likelihoodDensity(x, heads, tails));
        pos.push(betaPdf(x, post.alpha, post.beta));
        if (x > 0.03 && x < 0.97) top = Math.max(top, prior[i], lik[i], pos[i]);
      }
      const ymax = niceCeil(top * 1.1, 4);
      const sx = linear(0, 1, m.l, m.l + iw);
      const sy = linear(0, ymax, m.t + ih, m.t);
      const line = (ys: number[]) => pathOf(xs.map((x, i) => [sx(x), sy(Math.min(ys[i], ymax * 1.6))]));
      let g = `<defs><clipPath id="bayes-clip"><rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}"/></clipPath></defs>`;
      for (const v of ticks(0, ymax, 4)) {
        g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>`;
        g += `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" class="ax">${+v.toFixed(2)}</text>`;
      }
      for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
        g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="tick"/>`;
        g += `<text x="${sx(v)}" y="${m.t + ih + 17}" text-anchor="middle" class="ax">${v}</text>`;
      }
      g += `<text x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle" class="axt">Probability of heads, p</text>`;
      g += `<text transform="translate(12 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">Density</text>`;
      g += `<g clip-path="url(#bayes-clip)">`;
      const base = sy(0);
      const area = (from: number, to: number) => {
        const idx = Array.from(xs.keys()).filter((i) => xs[i] >= from && xs[i] <= to);
        if (idx.length < 2) return '';
        const pts = idx.map((i) => [sx(xs[i]), sy(Math.min(pos[i], ymax * 1.6))] as [number, number]);
        return `M${pts[0][0].toFixed(1)} ${base}${pathOf(pts).replace('M', 'L')}L${pts[pts.length - 1][0].toFixed(1)} ${base}Z`;
      };
      g += `<path d="${area(0, 1)}" class="area-pos"/>`;
      g += `<path d="${area(lo, hi)}" class="area-ci"/>`;
      g += `<path d="${line(prior)}" class="prior-line"/>`;
      g += `<path d="${line(pos)}" class="post-line"/>`;
      g += `<path d="${line(lik)}" class="lik-line"/>`;
      g += `</g>`;
      g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" class="baseline"/>`;
      if (showBox.checked) {
        const x = sx(trueP());
        g += `<line x1="${x}" x2="${x}" y1="${m.t}" y2="${m.t + ih}" class="truth-acc"/>`;
        const anchor = trueP() > 0.8 ? 'end' : 'start';
        const dx = anchor === 'end' ? -6 : 6;
        g += `<text x="${x + dx}" y="${m.t + 12}" text-anchor="${anchor}" class="acc-label">true p ${trueP().toFixed(2)}</text>`;
      }
      return g;
    },
  );

  function render(announce = false): void {
    const n = heads + tails;
    const post = betaUpdate(a0, b0, heads, tails);
    const [lo, hi] = credibleInterval(post.alpha, post.beta);
    const mean = betaMean(post.alpha, post.beta);
    out('flips').textContent = `${int(n)} (${int(heads)} heads, ${int(tails)} tails)`;
    out('prior').textContent = `Beta(${num(a0)}, ${num(b0)}), mean ${fx(betaMean(a0, b0), 3)}`;
    out('freq').textContent = n ? fx(heads / n, 3) : 'no data';
    out('post').textContent = `Beta(${num(post.alpha)}, ${num(post.beta)})`;
    out('mean').textContent = fx(mean, 3);
    out('ci').textContent = `${fx(lo, 3)} to ${fx(hi, 3)}`;
    out('seed').textContent = String(seed);
    note.hidden = !(a0 === 1 && b0 === 1);
    out('seq').textContent = recent.length ? recent.join(' ') : 'none yet';
    pOut.textContent = trueP().toFixed(2);
    plot.setLabel(`Prior Beta(${num(a0)}, ${num(b0)}), scaled likelihood and posterior Beta(${num(post.alpha)}, ${num(post.beta)}). Posterior mean ${fx(mean, 3)}, 95% credible interval ${fx(lo, 3)} to ${fx(hi, 3)}.`);
    plot.redraw();
    if (announce) {
      live.textContent = `${int(n)} flips, ${int(heads)} heads. Posterior mean ${fx(mean, 3)}. 95% credible interval ${fx(lo, 3)} to ${fx(hi, 3)}.${n ? ` Frequentist estimate ${fx(heads / n, 3)}.` : ''}`;
    }
  }

  function clearData(newSeed = false): void {
    if (newSeed) seed += 1;
    heads = 0;
    tails = 0;
    recent = [];
    rng = mulberry32(seed);
  }

  function markPrior(): void {
    let match = 'custom';
    for (const [name, [a, b]] of Object.entries(PRESETS)) if (a === a0 && b === b0) match = name;
    priorBtns.forEach((btn) => btn.setAttribute('aria-pressed', String(btn.dataset.bayesPrior === match)));
  }

  priorBtns.forEach((btn) =>
    btn.addEventListener('click', () => {
      const name = btn.dataset.bayesPrior ?? 'custom';
      if (PRESETS[name]) {
        [a0, b0] = PRESETS[name];
        aInput.value = String(a0);
        bInput.value = String(b0);
      } else {
        aInput.focus();
      }
      markPrior();
      render(true);
    }),
  );
  const readPrior = () => {
    const a = Number(aInput.value);
    const b = Number(bInput.value);
    if (!(a > 0) || !(b > 0)) return;
    a0 = Math.min(200, Math.max(0.5, a));
    b0 = Math.min(200, Math.max(0.5, b));
    markPrior();
    render();
  };
  aInput.addEventListener('input', readPrior);
  bInput.addEventListener('input', readPrior);
  aInput.addEventListener('change', () => {
    aInput.value = String(a0);
    render(true);
  });
  bInput.addEventListener('change', () => {
    bInput.value = String(b0);
    render(true);
  });

  pInput.addEventListener('input', () => {
    clearData();
    render(true);
  });
  showBox.addEventListener('change', () => plot.redraw());

  root.querySelectorAll<HTMLButtonElement>('[data-bayes-flip]').forEach((btn) =>
    btn.addEventListener('click', () => {
      const k = Number(btn.dataset.n);
      for (let i = 0; i < k; i++) {
        const h = rng() < trueP();
        if (h) heads++;
        else tails++;
        recent.push(h ? 'H' : 'T');
      }
      if (recent.length > 20) recent = recent.slice(-20);
      render(true);
    }),
  );
  need(root, '[data-bayes-reset]').addEventListener('click', () => {
    clearData();
    render(true);
  });
  need(root, '[data-bayes-seed]').addEventListener('click', () => {
    clearData(true);
    render(true);
  });

  markPrior();
  render();
}
