// Embedding projector: the controller. Owns the state and wires data, maths and plot together.
import { url } from '../../lib/url';
import { DataError, MAX_POINTS, buildCustomDataset, categoriesOf, decodeDataset, styleOfCategory, type Categories, type Dataset } from './data';
import { Tsne, mulberry32, nearestNeighbours, pca, gaussian, type Metric, type Neighbour, type Pca } from './logic';
import { ScatterPlot } from './plot';
import { debounce, h, need, nextFrame, prefersReducedMotion } from './dom';

type MethodId = 'pca' | 'tsne';
type DatasetId = 'iris' | 'digits' | 'words' | 'custom';

const FILES: Record<Exclude<DatasetId, 'custom'>, string> = {
  iris: url('/data/projector/iris.json'),
  digits: url('/data/projector/digits.json'),
  words: url('/data/projector/words.json'),
};
const NEIGHBOURS = 10;
const TSNE_FIRST_LIMIT = 1000;
const TSNE_EXTRA = 500;
const FRAME_BUDGET_MS = 10;
const number = new Intl.NumberFormat('en-US');
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export function init(): void {
  const root = document.getElementById('pj-lab');
  if (!root) return;
  const q = <T extends Element>(selector: string) => need<T>(root, selector);

  const datasetEl = q<HTMLSelectElement>('#pj-dataset');
  const methodBtns = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-method]'));
  const colourEl = q<HTMLSelectElement>('#pj-colour');
  const searchEl = q<HTMLInputElement>('#pj-search');
  const searchInfo = q<HTMLElement>('#pj-search-info');
  const statusEl = q<HTMLElement>('#pj-status');
  const liveEl = q<HTMLElement>('#pj-live');

  const pcaBox = q<HTMLElement>('#pj-pca');
  const axisXEl = q<HTMLSelectElement>('#pj-x');
  const axisYEl = q<HTMLSelectElement>('#pj-y');
  const varTiles = Array.from(root.querySelectorAll<HTMLElement>('[data-pc]'));
  const varNote = q<HTMLElement>('#pj-var-note');

  const tsneBox = q<HTMLElement>('#pj-tsne');
  const perpEl = q<HTMLInputElement>('#pj-perp');
  const perpOut = q<HTMLOutputElement>('#pj-perp-out');
  const lrEl = q<HTMLInputElement>('#pj-lr');
  const lrOut = q<HTMLOutputElement>('#pj-lr-out');
  const runBtn = q<HTMLButtonElement>('#pj-run');
  const pauseBtn = q<HTMLButtonElement>('#pj-pause');
  const resetBtn = q<HTMLButtonElement>('#pj-reset');
  const seedBtn = q<HTMLButtonElement>('#pj-seed');
  const iterEl = q<HTMLElement>('#pj-iter');
  const klEl = q<HTMLElement>('#pj-kl');
  const seedOut = q<HTMLElement>('#pj-seed-out');
  const tsneNote = q<HTMLElement>('#pj-tsne-note');

  const customBox = q<HTMLElement>('#pj-custom');
  const vecEl = q<HTMLTextAreaElement>('#pj-vec');
  const metaEl = q<HTMLTextAreaElement>('#pj-meta');
  const vecFile = q<HTMLInputElement>('#pj-vec-file');
  const metaFile = q<HTMLInputElement>('#pj-meta-file');
  const loadBtn = q<HTMLButtonElement>('#pj-load');
  const exampleBtn = q<HTMLButtonElement>('#pj-example');
  const errorEl = q<HTMLElement>('#pj-error');

  const plotHost = q<HTMLElement>('#pj-plot');
  const canvas = q<HTMLCanvasElement>('#pj-canvas');
  const tip = q<HTMLElement>('#pj-tip');
  const emptyEl = q<HTMLElement>('#pj-empty');
  const legendEl = q<HTMLElement>('#pj-legend');
  const captionEl = q<HTMLElement>('#pj-caption');
  const sourceEl = q<HTMLElement>('#pj-source');

  const selEmpty = q<HTMLElement>('#pj-sel-empty');
  const selBody = q<HTMLElement>('#pj-sel-body');
  const selLabel = q<HTMLElement>('#pj-sel-label');
  const selMeta = q<HTMLElement>('#pj-sel-meta');
  const selClear = q<HTMLButtonElement>('#pj-clear');
  const digitCanvas = q<HTMLCanvasElement>('#pj-digit');
  const nnList = q<HTMLOListElement>('#pj-nn');
  const metricBtns = Array.from(root.querySelectorAll<HTMLButtonElement>('[data-metric]'));

  // ---------- state ----------

  const cache = new Map<string, Dataset>();
  let custom: Dataset | null = null;
  let ds: Dataset | null = null;
  let method: MethodId = 'pca';
  let pcaResult: Pca | null = null;
  let axes: [number, number] = [0, 1];
  let layout: Float64Array = new Float64Array(0);

  let tsne: Tsne | null = null;
  let seed = 1;
  let perplexity = 30;
  let learningRate = 50;
  let running = false;
  let iterLimit = TSNE_FIRST_LIMIT;
  let raf = 0;
  let framesSinceKl = 0;
  let onScreen = true;

  let colourColumn = -1;
  let categories: Categories | null = null;
  const legendFilter = new Set<number>();
  let matches: Uint8Array | null = null;
  let selected = -1;
  let neighbours: Neighbour[] = [];
  let metric: Metric = 'cosine';
  let requestId = 0;
  let labelUnique = true;

  const plot = new ScatterPlot(plotHost, canvas, tip, {
    onSelect: (i) => select(i),
  });

  // ---------- helpers ----------

  const announce = (message: string) => {
    liveEl.textContent = message;
  };

  const rawLabel = (i: number): string => (ds ? ds.columns[ds.labelColumn].values[i] : '');
  /** Label for lists and tooltips. When labels repeat (a species, a digit) the row number tells points apart. */
  const labelOf = (i: number): string => (labelUnique ? rawLabel(i) : `${rawLabel(i)} #${i + 1}`);

  function tipText(i: number): string {
    if (!ds) return '';
    const raw = rawLabel(i);
    const col = colourColumn >= 0 ? ds.columns[colourColumn] : null;
    const group = col && col.values[i] !== raw ? col.values[i] : '';
    return group ? `${labelOf(i)} · ${group}` : labelOf(i);
  }

  function activeMask(): Uint8Array | null {
    if (!ds) return null;
    const searching = matches !== null;
    const filtering = legendFilter.size > 0 && categories !== null;
    if (!searching && !filtering) return null;
    const mask = new Uint8Array(ds.n);
    for (let i = 0; i < ds.n; i++) {
      const bySearch = !searching || matches![i] === 1;
      const byGroup = !filtering || legendFilter.has(categories!.index[i]);
      mask[i] = bySearch && byGroup ? 1 : 0;
    }
    return mask;
  }

  function pushHighlight(): void {
    plot.setHighlight(activeMask(), selected, neighbours.map((n) => n.index));
  }

  // ---------- data sets ----------

  async function fetchDataset(id: Exclude<DatasetId, 'custom'>): Promise<Dataset> {
    const hit = cache.get(id);
    if (hit) return hit;
    const res = await fetch(FILES[id]);
    if (!res.ok) throw new Error(`Could not load ${id} (${res.status}).`);
    const data = decodeDataset(await res.json());
    cache.set(id, data);
    return data;
  }

  async function chooseDataset(id: DatasetId): Promise<void> {
    const mine = ++requestId;
    stopRun();
    if (id === 'custom') {
      customBox.hidden = false;
      if (custom) await useDataset(custom);
      else clearDataset();
      return;
    }
    customBox.hidden = true;
    statusEl.textContent = 'Loading data…';
    statusEl.hidden = false;
    try {
      const data = await fetchDataset(id);
      if (mine !== requestId) return;
      await nextFrame();
      await useDataset(data);
    } catch (err) {
      if (mine !== requestId) return;
      statusEl.textContent = err instanceof Error ? err.message : 'Could not load the data.';
    }
  }

  function clearDataset(): void {
    ds = null;
    pcaResult = null;
    tsne = null;
    layout = new Float64Array(0);
    selected = -1;
    neighbours = [];
    matches = null;
    categories = null;
    plot.setLayout(layout, 0);
    plot.setHighlight(null, -1, []);
    emptyEl.hidden = false;
    statusEl.hidden = true;
    legendEl.replaceChildren();
    colourEl.replaceChildren(h('option', { attrs: { value: '-1' } }, 'None'));
    captionEl.textContent = 'Fig. 1 Paste or load vectors to see them here.';
    sourceEl.textContent = '';
    renderSelection();
    renderMethodPanels();
    syncControlsDisabled();
  }

  async function useDataset(data: Dataset): Promise<void> {
    stopRun();
    ds = data;
    labelUnique = new Set(data.columns[data.labelColumn].values).size === data.n;
    emptyEl.hidden = true;
    statusEl.textContent = `Computing PCA for ${number.format(data.n)} points…`;
    statusEl.hidden = false;
    await nextFrame();
    pcaResult = pca(data.vectors, data.n, data.d, Math.min(3, data.d));
    statusEl.hidden = true;
    axes = [0, Math.min(1, pcaResult.k - 1)];
    tsne = null;
    selected = -1;
    neighbours = [];
    matches = null;
    legendFilter.clear();
    searchEl.value = '';
    searchInfo.textContent = '';
    seed = 1;
    seedOut.textContent = String(seed);

    // Perplexity must stay below the number of points: cap the slider and keep the value inside it.
    const maxPerp = Math.max(2, Math.min(100, Math.floor((data.n - 1) / 3)));
    perpEl.max = String(maxPerp);
    perplexity = Math.min(30, maxPerp);
    perpEl.value = String(perplexity);
    learningRate = 50;
    lrEl.value = String(learningRate);

    // Colour options: any column with at most 18 distinct values.
    colourEl.replaceChildren(h('option', { attrs: { value: '-1' } }, 'None'));
    data.columns.forEach((c, i) => {
      if (categoriesOf(c.values)) colourEl.append(h('option', { attrs: { value: String(i) } }, c.name));
    });
    setColourColumn(data.colorColumn);
    plot.autoFit = true;
    populateAxisSelects();
    updateLayout();
    renderSelection();
    renderMethodPanels();
    syncControlsDisabled();
    sourceEl.textContent = '';
    sourceEl.append(h('b', {}, data.title), `: ${data.description} `, h('span', { class: 'muted' }, data.license ? `Source: ${data.source}. Licence: ${data.license}.` : data.source));
    announce(`${data.title} loaded. ${number.format(data.n)} points, ${number.format(data.d)} dimensions.`);
    if (method === 'tsne') startTsne(!prefersReducedMotion());
  }

  function setColourColumn(index: number): void {
    colourColumn = index;
    colourEl.value = String(index);
    categories = ds && index >= 0 ? categoriesOf(ds.columns[index].values) : null;
    legendFilter.clear();
    plot.setStyle(categories ? categories.index : null, ds ? ds.columns[ds.labelColumn].values : [], tipText);
    renderLegend();
    pushHighlight();
  }

  // ---------- layout: PCA or t-SNE ----------

  function pcaLayout(): Float64Array {
    const p = pcaResult!;
    const out = new Float64Array(p.n * 2);
    for (let i = 0; i < p.n; i++) {
      out[2 * i] = p.scores[i * p.k + axes[0]];
      out[2 * i + 1] = p.k > 1 ? p.scores[i * p.k + axes[1]] : 0;
    }
    return out;
  }

  function updateLayout(): void {
    if (!ds || !pcaResult) return;
    if (method === 'pca') {
      layout = pcaLayout();
      plot.setLayout(layout, ds.n);
      const ex = pcaResult.explained;
      plot.setCaptions(`PC${axes[0] + 1} · ${pct(ex[axes[0]])}`, pcaResult.k > 1 ? `PC${axes[1] + 1} · ${pct(ex[axes[1]])}` : '', '', true);
      renderVariance();
    } else {
      if (!tsne) createTsne();
      layout = tsne!.y;
      plot.setLayout(layout, ds.n);
      plot.setCaptions('', '', `t-SNE · iteration ${number.format(tsne!.iter)}`, false);
    }
    canvas.setAttribute('aria-label', `Scatter plot of ${number.format(ds.n)} points from ${ds.title}, ${method === 'pca' ? `PCA on PC${axes[0] + 1} and PC${axes[1] + 1}` : 't-SNE'}. Press plus or minus to zoom and the arrow keys to pan. Use the search box or the neighbours list to explore.`);
    renderCaption();
    pushHighlight();
  }

  function renderCaption(): void {
    if (!ds) return;
    const how = method === 'pca' ? `PCA on PC${axes[0] + 1} and PC${axes[1] + 1}` : 't-SNE';
    const by = colourColumn >= 0 ? `, coloured by ${ds.columns[colourColumn].name}` : '';
    captionEl.textContent = '';
    captionEl.append(h('b', {}, 'Fig. 1'), ` ${ds.title}, ${how}${by}. Scroll to zoom, drag to pan, click a point to select it.`);
  }

  function populateAxisSelects(): void {
    const k = pcaResult ? pcaResult.k : 3;
    for (const sel of [axisXEl, axisYEl]) {
      sel.replaceChildren(...Array.from({ length: k }, (_, i) => h('option', { attrs: { value: String(i) } }, `PC${i + 1}`)));
    }
    axisXEl.value = String(axes[0]);
    axisYEl.value = String(axes[1]);
    axisYEl.disabled = k < 2;
  }

  function renderVariance(): void {
    if (!pcaResult) return;
    const ex = pcaResult.explained;
    varTiles.forEach((tile, i) => {
      tile.hidden = i >= pcaResult!.k;
      if (i >= pcaResult!.k) return;
      tile.querySelector('dd')!.textContent = pct(ex[i]);
      tile.classList.toggle('on', i === axes[0] || i === axes[1]);
    });
    const shown = ex[axes[0]] + (pcaResult.k > 1 && axes[1] !== axes[0] ? ex[axes[1]] : 0);
    varNote.textContent =
      shown < 0.35
        ? `These two axes keep ${pct(shown)} of the variance, so most of the structure is hidden. Try t-SNE.`
        : `These two axes keep ${pct(shown)} of the variance.`;
  }

  // ---------- t-SNE ----------

  function createTsne(): void {
    if (!ds) return;
    tsne = new Tsne(ds.vectors, ds.n, ds.d, { perplexity, learningRate, seed });
    iterLimit = TSNE_FIRST_LIMIT;
    klEl.textContent = '–';
    framesSinceKl = 0;
  }

  function renderTsneStatus(): void {
    if (!tsne) {
      iterEl.textContent = '0';
      return;
    }
    iterEl.textContent = number.format(tsne.iter);
    plot.setCaptions('', '', tsne.ready ? `t-SNE · iteration ${number.format(tsne.iter)}` : `t-SNE · preparing ${Math.round(tsne.progress * 100)}%`, false);
    tsneNote.textContent = ds
      ? tsne.perplexity < perplexity - 0.05
        ? `Perplexity is limited to ${tsne.perplexity.toFixed(1)} by the ${number.format(ds.n)} points.`
        : tsne.ready
          ? 'Early on, points are pulled into tight groups. After 250 iterations they spread out.'
          : `Preparing the neighbour probabilities: ${Math.round(tsne.progress * 100)}%.`
      : '';
  }

  function setRunning(on: boolean): void {
    running = on;
    runBtn.disabled = on || !ds;
    pauseBtn.disabled = !on;
    resetBtn.disabled = !ds;
    runBtn.textContent = tsne && tsne.iter > 0 && !on ? 'Continue' : 'Run';
  }

  function startTsne(go: boolean): void {
    if (!ds || ds.n < 4) return;
    if (!tsne) {
      createTsne();
      layout = tsne!.y;
      plot.setLayout(layout, ds.n);
    }
    if (!go) {
      setRunning(false);
      renderTsneStatus();
      return;
    }
    if (tsne!.iter >= iterLimit) iterLimit = tsne!.iter + TSNE_EXTRA;
    setRunning(true);
    loop();
  }

  function stopRun(): void {
    cancelAnimationFrame(raf);
    if (running) {
      running = false;
      setRunning(false);
      if (tsne && tsne.ready && tsne.iter > 0) {
        klEl.textContent = tsne.klDivergence().toFixed(2);
        announce(`t-SNE paused at ${number.format(tsne.iter)} iterations. KL divergence ${klEl.textContent}.`);
      }
    }
  }

  function loop(): void {
    raf = requestAnimationFrame(() => {
      if (!running || !tsne) return;
      if (document.hidden || !onScreen) {
        stopRun();
        return;
      }
      tsne.advance(FRAME_BUDGET_MS);
      plot.setLayout(tsne.y, tsne.n);
      renderTsneStatus();
      if (tsne.ready && ++framesSinceKl >= 30) {
        framesSinceKl = 0;
        klEl.textContent = tsne.klDivergence().toFixed(2);
      }
      if (tsne.ready && tsne.iter >= iterLimit) {
        stopRun();
        return;
      }
      loop();
    });
  }

  const restartTsne = debounce(() => {
    const wasRunning = running;
    stopRun();
    tsne = null;
    updateLayout();
    renderTsneStatus();
    startTsne(wasRunning || !prefersReducedMotion());
  }, 220);

  // ---------- selection ----------

  function select(i: number): void {
    if (!ds) return;
    selected = i >= 0 && i < ds.n ? i : -1;
    neighbours = selected >= 0 ? nearestNeighbours(ds.vectors, ds.n, ds.d, selected, NEIGHBOURS, metric) : [];
    renderSelection();
    pushHighlight();
    if (selected >= 0) {
      announce(`Selected ${labelOf(selected)}. Nearest: ${neighbours.slice(0, 5).map((n) => labelOf(n.index)).join(', ')}.`);
    }
  }

  function drawDigit(target: HTMLCanvasElement, index: number): void {
    if (!ds?.image) return;
    const { width, height, max } = ds.image;
    target.width = width;
    target.height = height;
    const ctx = target.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(width, height);
    for (let p = 0; p < width * height; p++) {
      const v = 255 - Math.round((ds.vectors[index * ds.d + p] / max) * 255);
      img.data[4 * p] = img.data[4 * p + 1] = img.data[4 * p + 2] = v;
      img.data[4 * p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderSelection(): void {
    const has = ds !== null && selected >= 0;
    selEmpty.hidden = has;
    selBody.hidden = !has;
    selClear.hidden = !has;
    if (!ds || !has) return;
    const group = colourColumn >= 0 ? ds.columns[colourColumn].values[selected] : '';
    selLabel.textContent = labelOf(selected);
    const extras = ds.columns
      .map((c, i) => (i === ds!.labelColumn || c.values[selected] === rawLabel(selected) ? '' : `${c.name}: ${c.values[selected]}`))
      .filter(Boolean);
    const values = ds.d <= 6 ? Array.from({ length: ds.d }, (_, j) => `${ds!.dimNames?.[j] ?? `dim ${j + 1}`} ${ds!.vectors[selected * ds!.d + j]}`) : [];
    selMeta.textContent = [group && group !== rawLabel(selected) && !extras.length ? group : '', ...extras, ...values].filter(Boolean).join(' · ');
    digitCanvas.hidden = !ds.image;
    if (ds.image) {
      drawDigit(digitCanvas, selected);
      digitCanvas.setAttribute('aria-label', `Selected digit, ${labelOf(selected)}, as an ${ds.image.width} by ${ds.image.height} image`);
    }
    metricBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.metric === metric)));
    nnList.replaceChildren(
      ...neighbours.map((nb, rank) => {
        const thumb = ds!.image ? h('canvas', { class: 'pj-thumb', attrs: { 'aria-hidden': 'true' } }) : null;
        if (thumb) drawDigit(thumb, nb.index);
        const value = metric === 'cosine' ? `cos ${(1 - nb.distance).toFixed(3)}` : `dist ${nb.distance.toFixed(2)}`;
        const grp = colourColumn >= 0 && ds!.columns[colourColumn].values[nb.index] !== rawLabel(nb.index) ? ds!.columns[colourColumn].values[nb.index] : '';
        const btn = h('button', { class: 'pj-nb', attrs: { type: 'button', 'aria-label': `Select ${labelOf(nb.index)}, neighbour ${rank + 1}, ${value}` } }, h('span', { class: 'rank' }, String(rank + 1)), thumb, h('span', { class: 'name' }, labelOf(nb.index), grp ? h('span', { class: 'grp' }, grp) : null), h('span', { class: 'dist' }, value));
        btn.addEventListener('click', () => select(nb.index));
        return h('li', {}, btn);
      }),
    );
  }

  // ---------- legend and search ----------

  function renderLegend(): void {
    legendEl.replaceChildren();
    if (!categories || !ds) return;
    const counts = new Array<number>(categories.names.length).fill(0);
    categories.index.forEach((k) => counts[k]++);
    categories.names.forEach((name, k) => {
      const { colour, shape } = styleOfCategory(k);
      const marker = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      marker.setAttribute('viewBox', '0 0 12 12');
      marker.setAttribute('class', `mk c${colour + 1}`);
      marker.setAttribute('aria-hidden', 'true');
      const path = document.createElementNS('http://www.w3.org/2000/svg', shape === 'circle' ? 'circle' : shape === 'square' ? 'rect' : 'path');
      if (shape === 'circle') {
        path.setAttribute('cx', '6');
        path.setAttribute('cy', '6');
        path.setAttribute('r', '4.5');
      } else if (shape === 'square') {
        path.setAttribute('x', '1.8');
        path.setAttribute('y', '1.8');
        path.setAttribute('width', '8.4');
        path.setAttribute('height', '8.4');
      } else path.setAttribute('d', 'M6 0.8 L11.4 10.6 L0.6 10.6 Z');
      marker.append(path);
      const btn = h('button', { class: 'chip', attrs: { type: 'button', 'aria-pressed': String(legendFilter.has(k)) } }, marker, name, h('span', { class: 'count' }, String(counts[k])));
      btn.addEventListener('click', () => {
        if (legendFilter.has(k)) legendFilter.delete(k);
        else legendFilter.add(k);
        btn.setAttribute('aria-pressed', String(legendFilter.has(k)));
        pushHighlight();
      });
      legendEl.append(btn);
    });
  }

  function runSearch(): void {
    if (!ds) return;
    const text = searchEl.value.trim().toLowerCase();
    if (!text) {
      matches = null;
      searchInfo.textContent = '';
    } else {
      matches = new Uint8Array(ds.n);
      let count = 0;
      for (let i = 0; i < ds.n; i++) {
        if (ds.columns.some((c) => c.values[i].toLowerCase().includes(text))) {
          matches[i] = 1;
          count++;
        }
      }
      searchInfo.textContent = count === 0 ? 'No matches' : `${number.format(count)} ${count === 1 ? 'match' : 'matches'}`;
    }
    pushHighlight();
  }

  // ---------- panels ----------

  function renderMethodPanels(): void {
    pcaBox.hidden = method !== 'pca';
    tsneBox.hidden = method !== 'tsne';
    methodBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.method === method)));
    perpOut.textContent = String(perplexity);
    lrOut.textContent = String(learningRate);
    setRunning(running);
    renderTsneStatus();
  }

  function syncControlsDisabled(): void {
    const off = ds === null;
    for (const el of [axisXEl, axisYEl, perpEl, lrEl, colourEl, searchEl, runBtn, resetBtn, seedBtn]) el.disabled = off;
    pauseBtn.disabled = off || !running;
    if (ds) axisYEl.disabled = (pcaResult?.k ?? 0) < 2;
  }

  // ---------- events ----------

  datasetEl.addEventListener('change', () => void chooseDataset(datasetEl.value as DatasetId));

  methodBtns.forEach((btn) =>
    btn.addEventListener('click', () => {
      const next = btn.dataset.method as MethodId;
      if (next === method) return;
      if (running) stopRun();
      method = next;
      plot.autoFit = true;
      renderMethodPanels();
      updateLayout();
      if (method === 'tsne') startTsne(!prefersReducedMotion());
    }),
  );

  const onAxis = (changed: 'x' | 'y') => {
    let x = Number(axisXEl.value);
    let y = Number(axisYEl.value);
    if (x === y && (pcaResult?.k ?? 1) > 1) {
      // Same axis twice would draw a line. Move the other axis to a different component.
      const other = [0, 1, 2].filter((i) => i !== x && i < pcaResult!.k)[0];
      if (changed === 'x') y = other;
      else x = other;
    }
    axes = [x, y];
    axisXEl.value = String(x);
    axisYEl.value = String(y);
    plot.autoFit = true;
    updateLayout();
  };
  axisXEl.addEventListener('change', () => onAxis('x'));
  axisYEl.addEventListener('change', () => onAxis('y'));

  colourEl.addEventListener('change', () => {
    setColourColumn(Number(colourEl.value));
    renderCaption();
    renderSelection();
  });
  searchEl.addEventListener('input', debounce(runSearch, 100));
  searchEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && matches) {
      const first = matches.indexOf(1);
      if (first >= 0) select(first);
    } else if (e.key === 'Escape') {
      searchEl.value = '';
      runSearch();
    }
  });

  perpEl.addEventListener('input', () => {
    perplexity = Number(perpEl.value);
    perpOut.textContent = String(perplexity);
    restartTsne();
  });
  lrEl.addEventListener('input', () => {
    learningRate = Number(lrEl.value);
    lrOut.textContent = String(learningRate);
    if (tsne) tsne.learningRate = learningRate;
  });
  runBtn.addEventListener('click', () => startTsne(true));
  pauseBtn.addEventListener('click', () => stopRun());
  resetBtn.addEventListener('click', () => {
    stopRun();
    tsne = null;
    plot.autoFit = true;
    updateLayout();
    renderTsneStatus();
    setRunning(false);
    announce('t-SNE reset to its starting positions.');
  });
  seedBtn.addEventListener('click', () => {
    seed = (seed % 99) + 1;
    seedOut.textContent = String(seed);
    stopRun();
    tsne = null;
    plot.autoFit = true;
    updateLayout();
    startTsne(!prefersReducedMotion());
  });

  metricBtns.forEach((btn) =>
    btn.addEventListener('click', () => {
      metric = btn.dataset.metric as Metric;
      if (selected >= 0) select(selected);
      else metricBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.metric === metric)));
    }),
  );
  selClear.addEventListener('click', () => select(-1));

  q<HTMLButtonElement>('#pj-zin').addEventListener('click', () => plot.zoomBy(1.4));
  q<HTMLButtonElement>('#pj-zout').addEventListener('click', () => plot.zoomBy(1 / 1.4));
  q<HTMLButtonElement>('#pj-fit').addEventListener('click', () => plot.resetView());

  // ---------- "Your data" ----------

  const readFile = (input: HTMLInputElement, target: HTMLTextAreaElement) => {
    input.addEventListener('change', async () => {
      const file = input.files?.[0];
      if (!file) return;
      if (file.size > 8_000_000) {
        showError('That file is larger than 8 MB. This lab handles up to 2,000 points.');
        return;
      }
      target.value = await file.text();
      errorEl.hidden = true;
    });
  };
  readFile(vecFile, vecEl);
  readFile(metaFile, metaEl);

  function showError(message: string): void {
    errorEl.hidden = false;
    errorEl.textContent = message;
  }

  loadBtn.addEventListener('click', async () => {
    try {
      const data = buildCustomDataset(vecEl.value, metaEl.value);
      errorEl.hidden = true;
      custom = data;
      ++requestId;
      await useDataset(data);
    } catch (err) {
      if (err instanceof DataError) showError(err.message);
      else throw err;
    }
  });

  exampleBtn.addEventListener('click', () => {
    // Illustrative only: three seeded Gaussian clusters in 5 dimensions. Not real data.
    const rng = mulberry32(5);
    const centres = [[0, 0, 0, 0, 0], [4, 1, -2, 0, 3], [-3, 4, 1, 3, -2]];
    const names = ['cluster A', 'cluster B', 'cluster C'];
    const rows: string[] = [];
    const meta = ['label\tgroup'];
    for (let i = 0; i < 90; i++) {
      const c = i % 3;
      rows.push(centres[c].map((m) => (m + gaussian(rng)).toFixed(3)).join('\t'));
      meta.push(`point ${i + 1}\t${names[c]}`);
    }
    vecEl.value = rows.join('\n');
    metaEl.value = meta.join('\n');
    errorEl.hidden = true;
  });

  // ---------- lifecycle ----------

  new IntersectionObserver((entries) => {
    onScreen = entries.some((e) => e.isIntersecting);
  }).observe(plotHost);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && running) stopRun();
  });

  plot.setStyle(null, [], tipText);
  renderMethodPanels();
  void chooseDataset('iris');
  root.dataset.ready = 'true';

  // Limit shown in the empty-state text.
  q<HTMLElement>('#pj-limit').textContent = number.format(MAX_POINTS);
}
