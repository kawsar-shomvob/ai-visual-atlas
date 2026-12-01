import {
  createLln,
  runTrials,
  llnTruth,
  llnEstimate,
  llnTracked,
  llnBand,
  type LlnKind,
  type LlnRun,
} from './logic';
import { Plot, ticks, linear, logScale, pathOf, int, fx, need, reducedMotion, niceCeil } from './charts';

const MAX_TRIALS = 1_000_000;

export function initLln(root: HTMLElement): void {
  const kindBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-lln-kind]')];
  const coinField = need(root, '[data-lln-coin]');
  const dieField = need(root, '[data-lln-die]');
  const pInput = need<HTMLInputElement>(root, '[data-lln-p]');
  const pOut = need<HTMLOutputElement>(root, '[data-lln-pout]');
  const faceSel = need<HTMLSelectElement>(root, '[data-lln-face]');
  const logBox = need<HTMLInputElement>(root, '[data-lln-log]');
  const live = need(root, '[data-lln-live]');
  const title = need(root, '[data-lln-title]');
  const out = (k: string) => need(root, `[data-lln-out="${k}"]`);
  const runBtns = [...root.querySelectorAll<HTMLButtonElement>('[data-lln-run]')];

  let kind: LlnKind = 'coin';
  let seed = 1;
  let run: LlnRun = createLln(kind, 0.5, 6, seed);
  let pending = 0;
  let chunk = 1;
  let raf = 0;

  const label = () => (kind === 'coin' ? 'heads' : `face ${run.face}`);

  /* ---------- running proportion ---------- */
  const line = new Plot(
    need(root, '[data-lln-line]'),
    { aspect: 1.9, minH: 240, maxH: 380, label: 'Running proportion chart' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const m = { t: 12, r: 14, b: 40, l: 54 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const useLog = logBox.checked;
      const xmax = Math.max(10, run.n);
      const sx = useLog ? logScale(1, xmax, m.l, m.l + iw) : linear(0, xmax, m.l, m.l + iw);
      const sy = linear(0, 1, m.t + ih, m.t);
      const truth = llnTruth(run);
      let g = '';

      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>`;
        g += `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" class="ax">${v === 0 || v === 1 ? v : v.toFixed(2)}</text>`;
      }
      const xt: number[] = [];
      if (useLog) for (let v = 1; v <= xmax * 1.0001; v *= 10) xt.push(v);
      else xt.push(...ticks(0, xmax, 5));
      for (const v of xt) {
        g += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${m.t + ih}" y2="${m.t + ih + 4}" class="tick"/>`;
        g += `<text x="${sx(v)}" y="${m.t + ih + 17}" text-anchor="middle" class="ax">${int(v)}</text>`;
      }
      g += `<text x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle" class="axt">Trials n${useLog ? ' (log scale)' : ''}</text>`;
      g += `<text transform="translate(12 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">Proportion of ${label()}</text>`;

      // envelope: truth ± 2 sqrt(p(1-p)/n)
      const steps = 120;
      const lo = useLog ? 1 : 1;
      const up: [number, number][] = [];
      const dn: [number, number][] = [];
      for (let i = 0; i <= steps; i++) {
        const nv = useLog ? lo * (xmax / lo) ** (i / steps) : lo + ((xmax - lo) * i) / steps;
        const b = llnBand(nv, truth);
        up.push([sx(nv), sy(Math.min(1, truth + b))]);
        dn.push([sx(nv), sy(Math.max(0, truth - b))]);
      }
      g += `<path d="${pathOf(up)}${pathOf(dn.reverse()).replace('M', 'L')}Z" class="band"/>`;
      g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(truth)}" y2="${sy(truth)}" class="truth"/>`;
      g += `<text x="${m.l + iw - 4}" y="${sy(truth) - 6}" text-anchor="end" class="ax halo">true value ${fx(truth, 3)}</text>`;

      if (run.history.length) {
        const pts: [number, number][] = run.history.map((h) => [sx(h.n), sy(h.est)]);
        g += `<path d="${pathOf(pts)}" class="series"/>`;
        const last = pts[pts.length - 1];
        g += `<circle cx="${last[0]}" cy="${last[1]}" r="4.5" class="now"/>`;
      } else {
        g += `<text x="${m.l + iw / 2}" y="${m.t + ih / 2 - 28}" text-anchor="middle" class="hint">Run some trials to draw the line</text>`;
      }
      return g;
    },
  );

  /* ---------- outcome histogram ---------- */
  const hist = new Plot(
    need(root, '[data-lln-hist]'),
    { aspect: 2.6, minH: 190, maxH: 260, label: 'Outcome frequency chart' },
    (p) => {
      const W = p.width;
      const H = p.height;
      const m = { t: 20, r: 14, b: 46, l: 54 };
      const iw = W - m.l - m.r;
      const ih = H - m.t - m.b;
      const labels = kind === 'coin' ? ['Tails', 'Heads'] : ['1', '2', '3', '4', '5', '6'];
      const expected = kind === 'coin' ? [1 - run.p, run.p] : labels.map(() => 1 / 6);
      const tracked = kind === 'coin' ? 1 : run.face - 1;
      const freqs = run.counts.map((c) => (run.n ? c / run.n : 0));
      const ymax = Math.min(1, niceCeil(Math.max(...freqs, ...expected) * 1.18, 4));
      const sy = linear(0, ymax, m.t + ih, m.t);
      const slot = iw / labels.length;
      const bw = Math.min(slot * 0.62, 76);
      let g = '';
      for (const v of ticks(0, ymax, 4)) {
        g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>`;
        g += `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end" class="ax">${v}</text>`;
      }
      g += `<text transform="translate(12 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle" class="axt">Share of trials</text>`;
      labels.forEach((name, i) => {
        const cx = m.l + slot * (i + 0.5);
        const top = sy(freqs[i]);
        g += `<rect x="${cx - bw / 2}" y="${top}" width="${bw}" height="${Math.max(0, m.t + ih - top)}" class="${i === tracked ? 'bar-pos' : 'bar-dim'}" rx="2"/>`;
        g += `<line x1="${cx - bw / 2 - 6}" x2="${cx + bw / 2 + 6}" y1="${sy(expected[i])}" y2="${sy(expected[i])}" class="expect"/>`;
        if (run.n) g += `<text x="${cx}" y="${Math.min(top, sy(expected[i])) - 6}" text-anchor="middle" class="val-label">${fx(freqs[i], 3)}</text>`;
        g += `<text x="${cx}" y="${m.t + ih + 16}" text-anchor="middle" class="ax-strong">${name}</text>`;
        g += `<text x="${cx}" y="${m.t + ih + 31}" text-anchor="middle" class="ax">${int(run.counts[i])}</text>`;
      });
      g += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" class="baseline"/>`;
      return g;
    },
  );

  /* ---------- readouts ---------- */
  function readouts(): void {
    const est = llnEstimate(run);
    const truth = llnTruth(run);
    out('n').textContent = int(run.n);
    out('counts').textContent = kind === 'coin' ? `${int(run.counts[1])} heads, ${int(run.counts[0])} tails` : `${int(llnTracked(run))} of face ${run.face}`;
    out('est').textContent = run.n ? fx(est, 4) : '–';
    out('truth').textContent = fx(truth, 4);
    out('err').textContent = run.n ? `${est - truth >= 0 ? '+' : '−'}${fx(Math.abs(est - truth), 4)}` : '–';
    out('band').textContent = run.n ? `± ${fx(llnBand(run.n, truth), 4)}` : '–';
    out('seed').textContent = String(seed);
    title.textContent = `Running proportion of ${label()}`;
    line.setLabel(`Running proportion of ${label()} after ${int(run.n)} trials. ${run.n ? `Estimate ${fx(est, 3)}. ` : ''}True value ${fx(truth, 3)}.`);
    hist.setLabel(`Share of trials per outcome after ${int(run.n)} trials. Dashed marks show the true probabilities.`);
  }

  const announce = () => {
    const truth = llnTruth(run);
    live.textContent = run.n
      ? `After ${int(run.n)} trials the estimate is ${fx(llnEstimate(run), 3)}. The true value is ${fx(truth, 3)}.`
      : 'Experiment reset. No trials yet.';
  };

  const renderAll = () => {
    readouts();
    line.redraw();
    hist.redraw();
  };

  /* ---------- running ---------- */
  function stopAnimation(): void {
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    pending = 0;
    chunk = 1;
  }

  function frame(): void {
    raf = 0;
    const k = Math.min(chunk, pending);
    runTrials(run, k);
    pending -= k;
    renderAll();
    if (pending > 0) raf = requestAnimationFrame(frame);
    else {
      chunk = 1;
      announce();
    }
  }

  function enqueue(k: number): void {
    const room = MAX_TRIALS - run.n - pending;
    if (room <= 0) {
      live.textContent = `Limit of ${int(MAX_TRIALS)} trials reached. Reset to start again.`;
      return;
    }
    pending += Math.min(k, room);
    if (reducedMotion() || pending <= 1) {
      runTrials(run, pending);
      stopAnimation();
      renderAll();
      announce();
      return;
    }
    chunk = Math.max(chunk, Math.ceil(pending / 30));
    if (!raf) raf = requestAnimationFrame(frame);
  }

  function restart(): void {
    stopAnimation();
    const p = Number(pInput.value);
    run = createLln(kind, p, Number(faceSel.value), seed);
    pOut.textContent = p.toFixed(2);
    renderAll();
    announce();
  }

  /* ---------- controls ---------- */
  kindBtns.forEach((b) =>
    b.addEventListener('click', () => {
      kind = b.dataset.llnKind as LlnKind;
      kindBtns.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      coinField.hidden = kind !== 'coin';
      dieField.hidden = kind !== 'die';
      restart();
    }),
  );
  pInput.addEventListener('input', restart);
  faceSel.addEventListener('change', restart);
  logBox.addEventListener('change', () => line.redraw());
  runBtns.forEach((b) => b.addEventListener('click', () => enqueue(Number(b.dataset.n))));
  need(root, '[data-lln-reset]').addEventListener('click', restart);
  need(root, '[data-lln-seed]').addEventListener('click', () => {
    seed += 1;
    restart();
  });

  restart();
}
