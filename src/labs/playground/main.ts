import {
  DEFAULT_CONFIG,
  FEATURES,
  PRESETS,
  Session,
  buildFeatures,
  generateDataset,
  gridCoords,
  type Activation,
  type DatasetKind,
  type FeatureId,
  type Preset,
  type Regularizer,
  type SessionConfig,
} from './logic';
import { readPalette, watchTheme, type Palette } from './colors';
import { Heatmap } from './heatmap';
import { LossChart } from './chart';
import { NetworkDiagram, TILE } from './diagram';

/** Cells per side of the main decision-boundary heatmap. */
const GRID = 50;
/** Longest time one animation frame may spend training. */
const FRAME_BUDGET_MS = 9;
const MAX_HIDDEN_LAYERS = 6;
const MAX_NEURONS = 8;
const ANNOUNCE_EVERY_MS = 5000;
const DEFAULT_HINT = 'A preset sets the data, the features and the network, then starts training. Change any control afterwards.';

function $<T extends Element = HTMLElement>(root: ParentNode, sel: string): T {
  const e = root.querySelector<T>(sel);
  if (!e) throw new Error(`Playground: missing element ${sel}`);
  return e;
}
const $$ = <T extends Element>(root: ParentNode, sel: string): T[] => Array.from(root.querySelectorAll<T>(sel));

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const lossText = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : 'not finite');
/** Two significant digits, no trailing zeros: 0.03, 0.0001, 1.3, 10. */
const fmtRate = (v: number) => String(Number(v.toPrecision(2)));

export function init(): void {
  const root = document.getElementById('pg');
  if (!root) return;

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let session = new Session({ ...DEFAULT_CONFIG });
  let pal: Palette = readPalette();
  let playing = false;
  let speed = 3;
  let inView = true;
  let raf = 0;
  let activePreset: string | null = null;
  const last = { heat: 0, net: 0, chart: 0, stats: 0, announce: 0 };

  /* ------------------------------------------------------------ elements */
  const playBtn = $<HTMLButtonElement>(root, '#pg-play');
  const stepBtn = $<HTMLButtonElement>(root, '#pg-step');
  const resetBtn = $<HTMLButtonElement>(root, '#pg-reset');
  const epochOut = $(root, '#pg-epoch');
  const trainOut = $(root, '#pg-train');
  const testOut = $(root, '#pg-test');
  const warn = $(root, '#pg-warn');
  const live = $(root, '#pg-live');
  const hint = $(root, '#pg-hint');
  const dsButtons = $$<HTMLButtonElement>(root, '[data-ds]');
  const noise = $<HTMLInputElement>(root, '#pg-noise');
  const noiseOut = $(root, '#pg-noise-out');
  const split = $<HTMLInputElement>(root, '#pg-split');
  const splitOut = $(root, '#pg-split-out');
  const regen = $<HTMLButtonElement>(root, '#pg-regen');
  const seedOut = $(root, '#pg-seed');
  const featButtons = $$<HTMLButtonElement>(root, '[data-feature]');
  const lr = $<HTMLInputElement>(root, '#pg-lr');
  const lrOut = $(root, '#pg-lr-out');
  const batch = $<HTMLInputElement>(root, '#pg-batch');
  const batchOut = $(root, '#pg-batch-out');
  const actButtons = $$<HTMLButtonElement>(root, '[data-act]');
  const regButtons = $$<HTMLButtonElement>(root, '[data-reg]');
  const rate = $<HTMLSelectElement>(root, '#pg-rate');
  const speedButtons = $$<HTMLButtonElement>(root, '[data-speed]');
  const presetButtons = $$<HTMLButtonElement>(root, '[data-preset]');
  const layerDec = $<HTMLButtonElement>(root, '#pg-layer-dec');
  const layerInc = $<HTMLButtonElement>(root, '#pg-layer-inc');
  const layersOut = $(root, '#pg-layers-out');
  const netScroll = $(root, '#pg-net');
  const heatCanvas = $<HTMLCanvasElement>(root, '#pg-heat');
  const lossSvg = $<SVGSVGElement>(root, '#pg-loss');
  const trainKey = $(root, '#pg-key-train');
  const testKey = $(root, '#pg-key-test');

  const heat = new Heatmap(heatCanvas);
  const chart = new LossChart(lossSvg);
  const diagram = new NetworkDiagram(netScroll, {
    onNeurons(layer, delta) {
      const h = session.cfg.hidden.slice();
      h[layer] = Math.min(MAX_NEURONS, Math.max(1, h[layer] + delta));
      apply({ hidden: h });
      announce(`Hidden layer ${layer + 1} has ${h[layer]} ${h[layer] === 1 ? 'neuron' : 'neurons'}.`);
    },
  });

  /* ------------------------------------------------------- derived grids */
  const gridXY = gridCoords(GRID);
  const tileXY = gridCoords(TILE);
  let gridF: Float64Array = new Float64Array(0);
  let tileF: Float64Array = new Float64Array(0);
  const gridP: Float64Array = new Float64Array(GRID * GRID);
  let caps: Float64Array[] = [];

  function rebuildDerived(): void {
    gridF = buildFeatures(gridXY, GRID * GRID, session.cfg.features);
    tileF = buildFeatures(tileXY, TILE * TILE, session.cfg.features);
    caps = session.net.sizes.map((n) => new Float64Array(TILE * TILE * n));
    diagram.setStructure({
      inputLabels: session.cfg.features.map((id) => FEATURES.find((f) => f.id === id)?.label ?? id),
      hidden: session.cfg.hidden,
    });
  }

  /* --------------------------------------------------------------- paint */
  function paintHeat(): void {
    session.net.predictMany(gridF, GRID * GRID, gridP);
    heat.draw(gridP, GRID, { xs: session.data.xs, ys: session.data.ys, train: session.trainIdx, test: session.testIdx }, pal);
  }
  function paintNet(): void {
    session.net.forwardMany(tileF, TILE * TILE, caps);
    diagram.update(session.net, caps, pal);
  }
  function paintStats(): void {
    const s = session.last;
    epochOut.textContent = session.epoch.toLocaleString('en-US');
    trainOut.textContent = `${lossText(s.trainLoss)} · ${pct(s.trainAcc)}`;
    testOut.textContent = `${lossText(s.testLoss)} · ${pct(s.testAcc)}`;
    const h = session.history;
    const n = h.epochs.length;
    trainKey.textContent = n ? lossText(h.trainLoss[n - 1]) : '';
    testKey.textContent = n ? lossText(h.testLoss[n - 1]) : '';
  }
  /** Redraw everything that changed. Throttled while training unless `force` is set. */
  function paint(now: number, force: boolean): void {
    if (force || now - last.heat >= 33) {
      paintHeat();
      last.heat = now;
    }
    if (force || now - last.net >= 90) {
      paintNet();
      last.net = now;
    }
    if (force || now - last.chart >= 100) {
      chart.draw(session.history);
      last.chart = now;
    }
    if (force || now - last.stats >= 60) {
      paintStats();
      last.stats = now;
    }
  }

  function announce(text: string): void {
    live.textContent = text;
    last.announce = performance.now();
  }
  function progressText(): string {
    const s = session.last;
    return `Epoch ${session.epoch}. Train loss ${lossText(s.trainLoss)}, accuracy ${pct(s.trainAcc)}. Test loss ${lossText(s.testLoss)}, accuracy ${pct(s.testAcc)}.`;
  }

  /* --------------------------------------------------------------- loop */
  const shouldRun = () => playing && inView && !document.hidden && !session.diverged;

  function frame(now: number): void {
    raf = 0;
    if (!shouldRun()) return;
    const t0 = performance.now();
    let n = 0;
    do {
      session.runEpoch();
      n++;
    } while (n < speed && performance.now() - t0 < FRAME_BUDGET_MS && !session.diverged);
    paint(now, false);
    if (session.diverged) {
      setPlaying(false);
      showDivergence();
      return;
    }
    if (now - last.announce > ANNOUNCE_EVERY_MS) announce(progressText());
    schedule();
  }
  function schedule(): void {
    if (!raf && shouldRun()) raf = requestAnimationFrame(frame);
  }
  function setPlaying(p: boolean): void {
    playing = p;
    playBtn.classList.toggle('primary', !p);
    playBtn.querySelector('[data-play-icon]')?.toggleAttribute('hidden', p);
    playBtn.querySelector('[data-pause-icon]')?.toggleAttribute('hidden', !p);
    $(playBtn, '[data-label]').textContent = p ? 'Pause' : 'Play';
    schedule();
  }
  function showDivergence(): void {
    paint(performance.now(), true);
    warn.hidden = false;
    announce('Training diverged: the loss is no longer a finite number. Lower the learning rate and press Reset.');
  }

  /* ------------------------------------------------------------ controls */
  function setPressed(buttons: HTMLButtonElement[], on: (b: HTMLButtonElement) => boolean): void {
    for (const b of buttons) b.setAttribute('aria-pressed', String(on(b)));
  }

  function syncControls(): void {
    const c = session.cfg;
    setPressed(dsButtons, (b) => b.dataset.ds === c.dataset);
    noise.value = String(Math.round(c.noise * 100));
    noiseOut.textContent = `${Math.round(c.noise * 100)}%`;
    split.value = String(Math.round(c.trainFraction * 100));
    splitOut.textContent = `${Math.round(c.trainFraction * 100)}% train`;
    seedOut.textContent = String(c.seed);
    const on = new Set<FeatureId>(c.features);
    for (const b of featButtons) {
      const id = b.dataset.feature as FeatureId;
      b.setAttribute('aria-pressed', String(on.has(id)));
      b.disabled = on.size === 1 && on.has(id);
      b.title = b.disabled ? 'At least one input must stay on' : '';
    }
    lr.value = Math.log10(c.learningRate).toFixed(2);
    lrOut.textContent = fmtRate(c.learningRate);
    batch.value = String(c.batchSize);
    batchOut.textContent = String(c.batchSize);
    setPressed(actButtons, (b) => b.dataset.act === c.activation);
    setPressed(regButtons, (b) => b.dataset.reg === c.regularizer);
    rate.value = String(c.lambda);
    rate.disabled = c.regularizer === 'none';
    setPressed(speedButtons, (b) => Number(b.dataset.speed) === speed);
    setPressed(presetButtons, (b) => b.dataset.preset === activePreset);
    layersOut.textContent = String(c.hidden.length);
    layerDec.disabled = c.hidden.length === 0;
    layerInc.disabled = c.hidden.length >= MAX_HIDDEN_LAYERS;
  }

  /** Apply a settings change, repaint, and keep the UI in step. */
  function apply(patch: Partial<SessionConfig>, opts: { preset?: Preset } = {}): void {
    const reset = session.update(patch);
    activePreset = opts.preset ? opts.preset.id : activePreset && !reset ? activePreset : null;
    if (reset) {
      warn.hidden = true;
      rebuildDerived();
    }
    syncControls();
    hint.textContent = activePreset ? (PRESETS.find((p) => p.id === activePreset)?.hint ?? DEFAULT_HINT) : DEFAULT_HINT;
    paint(performance.now(), true);
    schedule();
  }

  // Transport
  playBtn.addEventListener('click', () => {
    setPlaying(!playing);
    if (!playing) announce(progressText());
  });
  stepBtn.addEventListener('click', () => {
    setPlaying(false);
    session.runEpoch();
    paint(performance.now(), true);
    if (session.diverged) showDivergence();
    else announce(progressText());
  });
  resetBtn.addEventListener('click', () => {
    session.reset();
    warn.hidden = true;
    paint(performance.now(), true);
    announce('Network reset. Epoch 0.');
    schedule();
  });
  speedButtons.forEach((b) =>
    b.addEventListener('click', () => {
      speed = Number(b.dataset.speed);
      syncControls();
    }),
  );

  // Presets
  presetButtons.forEach((b) =>
    b.addEventListener('click', () => {
      const preset = PRESETS.find((p) => p.id === b.dataset.preset);
      if (!preset) return;
      apply(preset.config, { preset });
      if (!reduceMotion.matches) setPlaying(true);
      announce(`${preset.label}. ${preset.hint}`);
    }),
  );

  // Data
  dsButtons.forEach((b) => b.addEventListener('click', () => apply({ dataset: b.dataset.ds as DatasetKind })));
  noise.addEventListener('input', () => apply({ noise: Number(noise.value) / 100 }));
  split.addEventListener('input', () => apply({ trainFraction: Number(split.value) / 100 }));
  regen.addEventListener('click', () => {
    apply({ seed: 1 + Math.floor(Math.random() * 999999) });
    announce(`New data. Seed ${session.cfg.seed}.`);
  });

  // Features
  featButtons.forEach((b) =>
    b.addEventListener('click', () => {
      const id = b.dataset.feature as FeatureId;
      const on = new Set<FeatureId>(session.cfg.features);
      if (on.has(id)) {
        if (on.size === 1) return;
        on.delete(id);
      } else on.add(id);
      apply({ features: FEATURES.map((f) => f.id).filter((f) => on.has(f)) });
    }),
  );

  // Training
  lr.addEventListener('input', () => apply({ learningRate: Number((10 ** Number(lr.value)).toPrecision(2)) }));
  batch.addEventListener('input', () => apply({ batchSize: Number(batch.value) }));
  actButtons.forEach((b) => b.addEventListener('click', () => apply({ activation: b.dataset.act as Activation })));
  regButtons.forEach((b) => b.addEventListener('click', () => apply({ regularizer: b.dataset.reg as Regularizer })));
  rate.addEventListener('change', () => apply({ lambda: Number(rate.value) }));

  // Layers
  layerInc.addEventListener('click', () => {
    const h = session.cfg.hidden.slice();
    if (h.length >= MAX_HIDDEN_LAYERS) return;
    h.push(h.length ? h[h.length - 1] : 4);
    apply({ hidden: h });
    announce(`${h.length} hidden ${h.length === 1 ? 'layer' : 'layers'}.`);
  });
  layerDec.addEventListener('click', () => {
    const h = session.cfg.hidden.slice();
    if (!h.length) return;
    h.pop();
    apply({ hidden: h });
    announce(`${h.length} hidden ${h.length === 1 ? 'layer' : 'layers'}.`);
  });

  /* ---------------------------------------------------- dataset previews */
  const thumbs = dsButtons.map((b) => ({ kind: b.dataset.ds as DatasetKind, canvas: $<HTMLCanvasElement>(b, 'canvas') }));
  function drawThumbs(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    for (const { kind, canvas } of thumbs) {
      const size = 44;
      canvas.width = size * dpr;
      canvas.height = size * dpr;
      const ctx = canvas.getContext('2d');
      if (!ctx) continue;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size, size);
      // The same generator the lab uses, with a small fixed sample.
      const d = generateDataset(kind, 90, kind === 'gauss' ? 0.1 : 0, 3);
      for (let i = 0; i < d.n; i++) {
        const x = ((d.xs[2 * i] + 6) / 12) * (size - 6) + 3;
        const y = ((6 - d.xs[2 * i + 1]) / 12) * (size - 6) + 3;
        ctx.beginPath();
        ctx.arc(x, y, 1.6, 0, Math.PI * 2);
        ctx.fillStyle = d.ys[i] === 1 ? pal.posCss : pal.negCss;
        ctx.fill();
      }
    }
  }

  /* -------------------------------------------------- observers and boot */
  const ro = new ResizeObserver(() => {
    if (heat.resize()) paintHeat();
    if (chart.resize()) chart.draw(session.history);
    diagram.resize();
  });
  ro.observe(heatCanvas);
  ro.observe(lossSvg);
  ro.observe(netScroll);

  watchTheme(() => {
    pal = readPalette();
    drawThumbs();
    diagram.setPalette(pal);
    paintHeat();
  });

  if ('IntersectionObserver' in window) {
    new IntersectionObserver((entries) => {
      inView = entries.some((e) => e.isIntersecting);
      schedule();
    }).observe(root);
  }
  document.addEventListener('visibilitychange', schedule);
  // Canvas text needs the web font. Redraw once it is ready.
  document.fonts?.ready.then(() => {
    pal = readPalette();
    paint(performance.now(), true);
  });

  heat.resize();
  chart.resize();
  rebuildDerived();
  syncControls();
  hint.textContent = DEFAULT_HINT;
  drawThumbs();
  paint(performance.now(), true);
  root.dataset.ready = 'true';
  // Start training at once unless the visitor asked for less motion.
  if (!reduceMotion.matches) setPlaying(true);
  else setPlaying(false);
}
