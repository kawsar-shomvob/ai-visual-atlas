import {
  PRESETS,
  ParseError,
  applyEdge,
  backwardPlan,
  clearGrads,
  descentStep,
  forwardAll,
  localDerivative,
  locate,
  parseExpression,
  seedGrad,
  type EdgeStep,
  type Graph,
  type Preset,
  type Value,
} from './logic';
import { backwardText, forwardText, num, opLabel, ruleText } from './explain';
import { edgePoints, layoutGraph, type Layout } from './layout';

const NS = 'http://www.w3.org/2000/svg';
const PARSE_DELAY_MS = 250;

function $<T extends Element = HTMLElement>(root: ParentNode, sel: string): T {
  const e = root.querySelector<T>(sel);
  if (!e) throw new Error(`Backprop: missing element ${sel}`);
  return e;
}
const $$ = <T extends Element>(root: ParentNode, sel: string): T[] => Array.from(root.querySelectorAll<T>(sel));

function svgEl<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string> = {}): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}
function htmlEl<K extends keyof HTMLElementTagNameMap>(name: K, props: Partial<HTMLElementTagNameMap[K]> & { class?: string } = {}): HTMLElementTagNameMap[K] {
  const e = document.createElement(name);
  const { class: cls, ...rest } = props;
  if (cls) e.className = cls;
  Object.assign(e, rest);
  return e;
}

const fmtRate = (v: number) => String(Number(v.toPrecision(2)));
/** Number-field text: up to 8 significant digits, so descent steps do not show 16-digit floats. */
const fmtInput = (v: number) => (Number.isFinite(v) ? String(Number(v.toPrecision(8))) : String(v));
/** Chart tick: 3 significant digits with a real minus sign. */
const fmtTick = (v: number) => String(Number(v.toPrecision(3))).replace('-', '−');

interface Current {
  mode: 'forward' | 'backward';
  node: Value;
  /** Backward only: the child that receives the update, and the edge. */
  child: Value | null;
  edge: EdgeStep | null;
}

interface State {
  graph: Graph;
  layout: Layout;
  /** Edges the backward walk visits. Edges into constants are skipped: a constant has no gradient worth showing. */
  plan: EdgeStep[];
  ids: Map<Value, number>;
  /** Op nodes already visited by the forward walk. */
  fwd: number;
  /** 0 = nothing, 1 = seed, then one more per edge. */
  bwd: number;
  cur: Current | null;
  history: number[];
  initial: Record<string, number>;
  presetId: string | null;
}

export function init(): void {
  const root = document.getElementById('bp');
  if (!root) return;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  const src = $<HTMLTextAreaElement>(root, '#bp-src');
  const errOut = $(root, '#bp-err');
  const noteOut = $(root, '#bp-note');
  const presetButtons = $$<HTMLButtonElement>(root, '[data-preset]');
  const fwdBtn = $<HTMLButtonElement>(root, '#bp-fwd');
  const bwdBtn = $<HTMLButtonElement>(root, '#bp-bwd');
  const allBtn = $<HTMLButtonElement>(root, '#bp-all');
  const clearBtn = $<HTMLButtonElement>(root, '#bp-clear');
  const progress = $(root, '#bp-progress');
  const phaseOut = $(root, '#bp-phase');
  const lineOut = $(root, '#bp-line');
  const whyOut = $(root, '#bp-why');
  const scroller = $(root, '#bp-scroll');
  const svg = $<SVGSVGElement>(root, '#bp-svg');
  const leavesBody = $(root, '#bp-leaves');
  const leavesNote = $(root, '#bp-leaves-note');
  const resetValues = $<HTMLButtonElement>(root, '#bp-reset-values');
  const lr = $<HTMLInputElement>(root, '#bp-lr');
  const lrOut = $(root, '#bp-lr-out');
  const descentBtn = $<HTMLButtonElement>(root, '#bp-descent');
  const lossOut = $(root, '#bp-loss');
  const chart = $<SVGSVGElement>(root, '#bp-chart');
  const tableBody = $(root, '#bp-table');

  let state: State;
  let rate = 0.1;
  let parseTimer = 0;

  /* ----------------------------------------------------------- build / load */

  function makeState(graph: Graph, presetId: string | null): State {
    forwardAll(graph);
    clearGrads(graph);
    const ids = new Map<Value, number>();
    graph.nodes.forEach((n, i) => ids.set(n, i));
    return {
      graph,
      layout: layoutGraph(graph),
      plan: backwardPlan(graph).filter((e) => e.parent.children[e.childIndex].op !== 'const'),
      ids,
      fwd: 0,
      bwd: 0,
      cur: null,
      history: [graph.root.data],
      initial: Object.fromEntries(graph.leaves.map((l) => [l.label, l.data])),
      presetId,
    };
  }

  /** Parse `text`. Keeps current leaf values and trainable flags by name. Returns the graph or null on error. */
  function parseText(text: string, values: Record<string, number>, trainable: ReadonlySet<string>): Graph | null {
    try {
      const g = parseExpression(text, values);
      for (const l of g.leaves) l.trainable = trainable.has(l.label);
      forwardAll(g);
      setError('');
      return g;
    } catch (e) {
      if (e instanceof ParseError) {
        const { line, col } = locate(text, e.pos);
        const where = text.includes('\n') ? `Line ${line}, column ${col}` : `Column ${col}`;
        setError(`${where}: ${e.message}`);
        return null;
      }
      throw e;
    }
  }

  function setError(msg: string): void {
    errOut.textContent = msg;
    errOut.hidden = msg === '';
    src.setAttribute('aria-invalid', String(msg !== ''));
  }

  function adopt(graph: Graph, presetId: string | null): void {
    state = makeState(graph, presetId);
    buildLeaves();
    setReadout('Ready', 'Press Forward step to compute the first node, or Run all.', 'Each box shows its value (data) and its gradient (grad). The gradient is a dash until the backward pass has run.');
    render();
    drawChart();
    updateLossText(null);
  }

  function currentValues(): Record<string, number> {
    return state ? Object.fromEntries(state.graph.leaves.map((l) => [l.label, l.data])) : {};
  }
  function currentTrainable(): Set<string> {
    return new Set(state ? state.graph.leaves.filter((l) => l.trainable).map((l) => l.label) : []);
  }

  function loadPreset(p: Preset): void {
    src.value = p.source;
    const g = parseText(p.source, p.values, new Set(p.trainable));
    if (!g) return;
    rate = p.learningRate;
    lr.value = Math.log10(rate).toFixed(2);
    lrOut.textContent = fmtRate(rate);
    adopt(g, p.id);
    noteOut.textContent = `${p.note} Starting values are illustrative.`;
    presetButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.preset === p.id)));
  }

  /* ------------------------------------------------------------- readout */

  function setReadout(phase: string, line: string, why: string): void {
    phaseOut.textContent = phase;
    lineOut.textContent = line;
    // A value that is not a finite number needs an explanation, whatever the step was.
    const bad = state && state.graph.nodes.some((n) => !Number.isFinite(n.data));
    whyOut.textContent = bad ? `${why} Some values are not finite numbers: look for a division by zero, or a log of zero or a negative number.` : why;
  }

  function updateLossText(text: string | null): void {
    const v = state.graph.root.data;
    lossOut.textContent = text ?? `Output ${state.graph.root.name} = ${num(v)}`;
  }

  /* --------------------------------------------------------------- render */

  function render(): void {
    renderGraph();
    renderTable();
    syncLeaves();
    updateButtons();
  }

  function updateButtons(): void {
    const ops = state.graph.ops.length;
    const total = state.plan.length + 1;
    fwdBtn.disabled = state.fwd >= ops;
    bwdBtn.disabled = state.fwd < ops || state.bwd >= total;
    clearBtn.disabled = state.bwd === 0;
    const next = state.fwd < ops ? fwdBtn : state.bwd < total ? bwdBtn : descentBtn;
    for (const b of [fwdBtn, bwdBtn, descentBtn]) b.classList.toggle('primary', b === next);
    progress.textContent = ops === 0 ? 'Nothing to compute yet. Add an operator.' : `Forward ${state.fwd} of ${ops} · Backward ${state.bwd} of ${total}`;
  }

  function shortName(n: string): string {
    return n.length > 11 ? `${n.slice(0, 10)}…` : n;
  }

  function renderGraph(): void {
    const { graph, layout, cur, plan, bwd, fwd, ids } = state;
    const { nodeW, nodeH } = layout.options;
    svg.setAttribute('width', String(layout.width));
    svg.setAttribute('height', String(layout.height));
    svg.setAttribute('viewBox', `0 0 ${layout.width} ${layout.height}`);
    svg.setAttribute(
      'aria-label',
      `Computation graph with ${graph.nodes.length} nodes. The output is ${graph.root.name}. The table below the graph lists every node.`,
    );
    svg.replaceChildren();

    const opIndex = new Map<Value, number>();
    graph.ops.forEach((n, i) => opIndex.set(n, i));
    const doneEdges = new Set(plan.slice(0, Math.max(0, bwd - 1)));
    const planKey = (e: EdgeStep) => `${ids.get(e.parent)}:${e.childIndex}`;
    const done = new Set([...doneEdges].map(planKey));
    const curEdge = cur?.edge ? planKey(cur.edge) : null;

    const gEdges = svgEl('g', { class: 'bp-edges' });
    for (const parent of graph.nodes) {
      parent.children.forEach((_child, i) => {
        const { x1, y1, x2, y2 } = edgePoints(layout, parent, i);
        const xm = (x1 + x2) / 2;
        const key = `${ids.get(parent)}:${i}`;
        const cls = ['bp-edge'];
        if (curEdge === key) cls.push('cur');
        else if (cur?.mode === 'forward' && cur.node === parent) cls.push('lit');
        else if (done.has(key)) cls.push('done');
        gEdges.append(svgEl('path', { class: cls.join(' '), d: `M${x1} ${y1}C${xm} ${y1} ${xm} ${y2} ${x2} ${y2}` }));
        if (curEdge === key) {
          const label = svgEl('text', { class: 'bp-edge-label', x: String((x1 + x2) / 2), y: String((y1 + y2) / 2 - 6), 'text-anchor': 'middle' });
          label.textContent = cur?.edge ? `local ${num(localDerivative(cur.edge.parent, cur.edge.childIndex))}` : '';
          gEdges.append(label);
        }
      });
    }

    const gNodes = svgEl('g', { class: 'bp-nodes' });
    const showGrad = bwd > 0;
    for (const node of graph.nodes) {
      const p = layout.placed.get(node);
      if (!p) continue;
      const isConst = node.op === 'const';
      const isLeaf = node.op === 'leaf';
      const cls = ['bp-node', isLeaf ? 'leaf' : isConst ? 'const' : 'op'];
      if (node === graph.root) cls.push('root');
      if (cur && cur.node === node) cls.push('cur');
      if (cur?.child === node) cls.push('tgt');
      const oi = opIndex.get(node);
      if (oi !== undefined && oi >= fwd) cls.push('pending');
      const g = svgEl('g', { class: cls.join(' '), transform: `translate(${p.x} ${p.y})` });
      const grad = node.grad;
      const gradKnown = showGrad && !isConst;
      const title = svgEl('title');
      title.textContent = `${node.name}${isLeaf ? ' (leaf)' : isConst ? ' (constant)' : `, ${opLabel(node)}`}. Value ${num(node.data)}${gradKnown ? `. Gradient ${num(grad)}` : ''}`;
      g.append(title, svgEl('rect', { class: 'bp-box', width: String(nodeW), height: String(nodeH), rx: '8' }));
      if (gradKnown) {
        g.append(svgEl('line', { class: `bp-strip ${grad > 0 ? 'pos' : grad < 0 ? 'neg' : 'zero'}`, x1: '7', y1: '10', x2: '7', y2: String(nodeH - 10) }));
      }
      const name = svgEl('text', { class: 'bp-name', x: '16', y: isConst ? String(nodeH / 2 + 4) : '19' });
      name.textContent = shortName(node.name);
      g.append(name);
      const tag = isLeaf ? (node.trainable ? 'train' : '') : isConst ? 'const' : opLabel(node);
      if (tag) {
        const t = svgEl('text', { class: isLeaf ? 'bp-tag' : 'bp-op', x: String(nodeW - 10), y: isConst ? String(nodeH / 2 + 4) : '19', 'text-anchor': 'end' });
        t.textContent = tag;
        g.append(t);
      }
      if (!isConst) {
        const l1 = svgEl('text', { class: 'bp-lab', x: '16', y: '38' });
        l1.textContent = 'data';
        const v1 = svgEl('text', { class: 'bp-val', x: String(nodeW - 10), y: '38', 'text-anchor': 'end' });
        v1.textContent = num(node.data);
        const l2 = svgEl('text', { class: 'bp-lab', x: '16', y: '53' });
        l2.textContent = 'grad';
        const v2 = svgEl('text', { class: `bp-val bp-grad${gradKnown ? '' : ' none'}`, x: String(nodeW - 10), y: '53', 'text-anchor': 'end' });
        v2.textContent = gradKnown ? num(grad) : '–';
        g.append(l1, v1, l2, v2);
      }
      gNodes.append(g);
    }
    svg.append(gEdges, gNodes);
  }

  function ensureVisible(node: Value): void {
    const p = state.layout.placed.get(node);
    if (!p) return;
    const { nodeW } = state.layout.options;
    const left = scroller.scrollLeft;
    const right = left + scroller.clientWidth;
    let target = left;
    if (p.x - 24 < left) target = Math.max(0, p.x - 24);
    else if (p.x + nodeW + 24 > right) target = p.x + nodeW + 24 - scroller.clientWidth;
    if (target !== left) scroller.scrollTo({ left: target, behavior: reduceMotion.matches ? 'auto' : 'smooth' });
  }

  function renderTable(): void {
    tableBody.replaceChildren();
    const showGrad = state.bwd > 0;
    for (const n of state.graph.nodes) {
      const tr = htmlEl('tr');
      const kind = n.op === 'leaf' ? 'leaf' : n.op === 'const' ? 'constant' : opLabel(n);
      const inputs = n.children.map((c) => c.name).join(', ');
      const cells = [n.name, kind, inputs || '–', num(n.data), showGrad && n.op !== 'const' ? num(n.grad) : '–'];
      cells.forEach((text, i) => {
        const td = htmlEl(i === 0 ? 'th' : 'td', { textContent: text });
        if (i === 0) td.scope = 'row';
        if (i >= 3) td.className = 'r num';
        if (i === 0) td.className = 'mono';
        tr.append(td);
      });
      tableBody.append(tr);
    }
  }

  /* ---------------------------------------------------------------- leaves */

  const leafRows = new Map<Value, { input: HTMLInputElement; grad: HTMLElement; box: HTMLInputElement }>();

  function buildLeaves(): void {
    leavesBody.replaceChildren();
    leafRows.clear();
    const { graph } = state;
    leavesNote.hidden = graph.leaves.length > 0;
    for (const leaf of graph.leaves) {
      const tr = htmlEl('tr');
      const th = htmlEl('th', { textContent: leaf.name, className: 'mono' });
      th.scope = 'row';
      const input = htmlEl('input', { type: 'number', className: 'mono bp-leaf-input' });
      input.step = 'any';
      input.value = fmtInput(leaf.data);
      input.setAttribute('aria-label', `Value of ${leaf.name}`);
      input.addEventListener('input', () => {
        const v = input.value.trim() === '' ? Number.NaN : Number(input.value);
        input.setAttribute('aria-invalid', String(!Number.isFinite(v)));
        if (!Number.isFinite(v)) return;
        leaf.data = v;
        valuesChanged();
      });
      const box = htmlEl('input', { type: 'checkbox' });
      box.checked = leaf.trainable;
      box.setAttribute('aria-label', `${leaf.name} is trainable`);
      box.addEventListener('change', () => {
        leaf.trainable = box.checked;
        render();
      });
      const grad = htmlEl('td', { className: 'r num' });
      const tdIn = htmlEl('td');
      tdIn.append(input);
      const tdBox = htmlEl('td', { className: 'c' });
      tdBox.append(box);
      tr.append(th, tdIn, tdBox, grad);
      leavesBody.append(tr);
      leafRows.set(leaf, { input, grad, box });
    }
  }

  function syncLeaves(): void {
    for (const [leaf, row] of leafRows) {
      if (document.activeElement !== row.input) row.input.value = fmtInput(leaf.data);
      row.box.checked = leaf.trainable;
      row.grad.textContent = state.bwd > 0 ? num(leaf.grad) : '–';
    }
  }

  /** A leaf value changed by hand: recompute, clear gradients and the loss history. */
  function valuesChanged(): void {
    forwardAll(state.graph);
    clearGrads(state.graph);
    state.fwd = state.graph.ops.length;
    state.bwd = 0;
    state.cur = null;
    state.history = [state.graph.root.data];
    setReadout('Values updated', `${state.graph.root.name} = ${num(state.graph.root.data)}`, 'Forward values are recomputed. Gradients are cleared. Run the backward pass again.');
    render();
    drawChart();
    updateLossText(null);
  }

  /* -------------------------------------------------------------- stepping */

  function forwardStep(): void {
    const ops = state.graph.ops;
    if (state.fwd >= ops.length) return;
    const node = ops[state.fwd];
    state.fwd++;
    state.cur = { mode: 'forward', node, child: null, edge: null };
    setReadout(`Forward ${state.fwd} of ${ops.length}`, forwardText(node), 'The value of a node comes from the values of its inputs, so we go left to right.');
    render();
    ensureVisible(node);
  }

  function backwardStep(): void {
    const total = state.plan.length + 1;
    if (state.fwd < state.graph.ops.length || state.bwd >= total) return;
    if (state.bwd === 0) {
      seedGrad(state.graph);
      state.bwd = 1;
      const r = state.graph.root;
      state.cur = { mode: 'backward', node: r, child: null, edge: null };
      setReadout(`Backward 1 of ${total}`, `grad(${r.name}) = 1`, `The output changes by 1 when ${r.name} changes by 1, so the backward pass starts with 1. Then it works right to left.`);
      render();
      ensureVisible(r);
      return;
    }
    const edge = state.plan[state.bwd - 1];
    const res = applyEdge(edge);
    state.bwd++;
    state.cur = { mode: 'backward', node: edge.parent, child: res.child, edge };
    setReadout(`Backward ${state.bwd} of ${total}`, backwardText(res), ruleText(edge.parent, edge.childIndex));
    render();
    ensureVisible(res.child);
  }

  function runAll(): void {
    const g = state.graph;
    forwardAll(g);
    state.fwd = g.ops.length;
    seedGrad(g);
    for (const e of state.plan) applyEdge(e);
    state.bwd = state.plan.length + 1;
    state.cur = null;
    const parts = g.leaves.map((l) => `grad(${l.name}) = ${num(l.grad)}`);
    setReadout('Forward and backward done', `${g.root.name} = ${num(g.root.data)}`, parts.length ? parts.join(' · ') : 'There are no leaves.');
    render();
  }

  function resetGrads(): void {
    clearGrads(state.graph);
    state.bwd = 0;
    state.cur = null;
    setReadout('Gradients cleared', 'All grad values are back to a dash.', 'Forward values stay. Press Backward step to start the backward pass again.');
    render();
  }

  function descent(): void {
    const g = state.graph;
    if (!g.leaves.some((l) => l.trainable)) {
      setReadout('No trainable leaf', 'Tick Trainable on at least one leaf first.', 'A descent step only moves the leaves you mark as trainable.');
      return;
    }
    const r = descentStep(g, rate);
    clearGrads(g);
    state.fwd = g.ops.length;
    state.bwd = 0;
    state.cur = null;
    state.history.push(r.after);
    const shown = r.updates.slice(0, 4).map((u) => `${u.leaf.name} ${num(u.from)} → ${num(u.to)}`);
    const more = r.updates.length > shown.length ? ` and ${r.updates.length - shown.length} more` : '';
    const better = r.after < r.before;
    setReadout(
      `Descent step ${state.history.length - 1}`,
      `${g.root.name}: ${num(r.before)} → ${num(r.after)}`,
      `data −= ${fmtRate(rate)} × grad. ${shown.join(', ')}${more}. ${better ? 'The output went down.' : 'The output did not go down: try a smaller learning rate.'}`,
    );
    updateLossText(`Output before ${num(r.before)} · after ${num(r.after)}`);
    render();
    drawChart();
  }

  /* ----------------------------------------------------------------- chart */

  function drawChart(): void {
    const r = chart.getBoundingClientRect();
    const w = Math.max(80, Math.round(r.width));
    const h = Math.max(60, Math.round(r.height));
    chart.setAttribute('viewBox', `0 0 ${w} ${h}`);
    chart.replaceChildren();
    const m = { l: 44, r: 12, t: 12, b: 22 };
    const pw = w - m.l - m.r;
    const ph = h - m.t - m.b;
    const ys = state.history.filter((v) => Number.isFinite(v));
    const lo0 = ys.length ? Math.min(...ys) : 0;
    const hi0 = ys.length ? Math.max(...ys) : 1;
    const pad = hi0 === lo0 ? Math.max(0.5, Math.abs(hi0) * 0.1) : (hi0 - lo0) * 0.08;
    const lo = lo0 - pad;
    const hi = hi0 + pad;
    const n = state.history.length;
    const X = (i: number) => m.l + (n <= 1 ? 0 : (i / (n - 1)) * pw);
    const Y = (v: number) => m.t + ph - ((v - lo) / (hi - lo)) * ph;
    for (const v of [hi0, lo0]) {
      const y = Y(v);
      chart.append(svgEl('line', { class: 'bp-gridline', x1: String(m.l), x2: String(m.l + pw), y1: String(y), y2: String(y) }));
      const t = svgEl('text', { class: 'bp-tick', x: String(m.l - 6), y: String(y + 3.5), 'text-anchor': 'end' });
      t.textContent = fmtTick(v);
      chart.append(t);
      if (hi0 === lo0) break;
    }
    const x0 = svgEl('text', { class: 'bp-tick', x: String(m.l), y: String(h - 6), 'text-anchor': 'start' });
    x0.textContent = 'start';
    const x1 = svgEl('text', { class: 'bp-tick', x: String(m.l + pw), y: String(h - 6), 'text-anchor': 'end' });
    x1.textContent = n > 1 ? `step ${n - 1}` : '';
    chart.append(x0, x1);
    let d = '';
    state.history.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      d += `${d ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`;
    });
    if (d) chart.append(svgEl('path', { class: 'bp-trace', d }));
    state.history.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      chart.append(svgEl('circle', { class: i === n - 1 ? 'bp-pt last' : 'bp-pt', cx: String(X(i)), cy: String(Y(v)), r: i === n - 1 ? '4' : '2.5' }));
    });
  }

  /* ---------------------------------------------------------------- events */

  fwdBtn.addEventListener('click', forwardStep);
  bwdBtn.addEventListener('click', backwardStep);
  allBtn.addEventListener('click', runAll);
  clearBtn.addEventListener('click', resetGrads);
  descentBtn.addEventListener('click', descent);
  presetButtons.forEach((b) =>
    b.addEventListener('click', () => {
      const p = PRESETS.find((x) => x.id === b.dataset.preset);
      if (p) loadPreset(p);
    }),
  );
  lr.addEventListener('input', () => {
    rate = Number((10 ** Number(lr.value)).toPrecision(2));
    lrOut.textContent = fmtRate(rate);
  });
  resetValues.addEventListener('click', () => {
    for (const l of state.graph.leaves) if (l.label in state.initial) l.data = state.initial[l.label];
    valuesChanged();
    setReadout('Values reset', `${state.graph.root.name} = ${num(state.graph.root.data)}`, 'Leaf values are back to where this expression started.');
  });
  src.addEventListener('input', () => {
    window.clearTimeout(parseTimer);
    parseTimer = window.setTimeout(() => {
      const g = parseText(src.value, currentValues(), currentTrainable());
      if (!g) return;
      presetButtons.forEach((b) => b.setAttribute('aria-pressed', 'false'));
      noteOut.textContent = 'Your expression. Starting values are illustrative: edit them in the table below the graph.';
      adopt(g, null);
    }, PARSE_DELAY_MS);
  });

  let resizeTimer = 0;
  new ResizeObserver(() => {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(drawChart, 80);
  }).observe(chart);

  /* ------------------------------------------------------------------ boot */
  loadPreset(PRESETS[0]);
  root.dataset.ready = 'true';
}
