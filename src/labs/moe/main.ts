import {
  makeTokens,
  makeRouter,
  cloneRouter,
  route,
  applyCapacity,
  capacityFor,
  balanceOf,
  auxLoss,
  trainStep,
  defaultLr,
  moeParams,
  CLUSTERS,
  type RouterWeights,
  type Token,
} from './logic';
import { Plot, need, fx, clamp, frameThrottle, reducedMotion, esc } from './charts';
import { geometry, drawRouter, drawLoss, describeCell, cellAt, hoverRect, type Geo, type RouterView } from './view';

/** Gradient steps per click of the train button. */
const TRAIN_STEPS = 48;

const trim = (v: number): string => (Number.isInteger(v) ? String(v) : v.toFixed(1));
const num = (v: number, d = 2): string => v.toLocaleString('en-US', { maximumFractionDigits: d });

export function init(): void {
  const root = document.querySelector<HTMLElement>('[data-moe]');
  if (!root) return;

  const inp = (k: string) => need<HTMLInputElement>(root, `[data-moe-in="${k}"]`);
  const val = (k: string) => need<HTMLOutputElement>(root, `[data-moe-val="${k}"]`);
  const stat = (k: string) => need(root, `[data-moe-stat="${k}"]`);
  const statSub = (k: string) => need(root, `[data-moe-sub="${k}"]`);
  const out = (k: string) => need(root, `[data-moe-out="${k}"]`);
  const live = need(root, '[data-moe-live]');
  const summary = need(root, '[data-moe-summary]');
  const inspect = need(root, '[data-moe-inspect]');
  const plotHost = need(root, '[data-moe-plot]');
  const trainBtn = need<HTMLButtonElement>(root, '[data-moe-train]');
  const details = need<HTMLDetailsElement>(root, '[data-moe-details]');
  const expertTable = need(root, '[data-moe-table="experts"]');
  const tokenTable = need(root, '[data-moe-table="tokens"]');
  const kHint = need(root, '[data-moe-khint]');

  /* ---------- state ---------- */
  const s = { seed: 1, N: 16, E: 8, k: 2, noise: 0, cf: 1.25, alpha: 0.01 };
  let tokens: Token[] = makeTokens(s.seed, s.N);
  let base: RouterWeights = makeRouter(s.seed, s.E);
  let w: RouterWeights = cloneRouter(base);
  let history: number[] = [];
  let view: RouterView;
  let geo: Geo = geometry(800, s.N, s.E);
  let raf = 0;
  let remaining = 0;
  let runStart: { loss: number; busy: number } | null = null;

  const effK = () => Math.min(s.k, s.E);
  const cfg = () => ({ k: effK(), noise: s.noise, seed: s.seed });

  function compute(): RouterView {
    const k = effK();
    const routing = route(tokens, w, cfg());
    const cap = applyCapacity(routing.picks, s.E, capacityFor(s.cf, s.N, k, s.E));
    return { tokens, E: s.E, k, routing, cap, bal: balanceOf(routing) };
  }
  view = compute();

  /* ---------- plots ---------- */
  const plot = new Plot(
    plotHost,
    'Router assignment matrix with expert load bars',
    (hw) => {
      geo = geometry(hw, s.N, s.E);
      return { w: geo.W, h: geo.H };
    },
    () => drawRouter(view, geo),
  );
  const lossPlot = new Plot(
    need(root, '[data-moe-loss]'),
    'Auxiliary loss during training',
    (hw) => ({ w: hw, h: clamp(Math.round(hw / 2.4), 180, 260) }),
    (p) => drawLoss(history, s.alpha, p.width, p.height),
  );

  /* ---------- readouts ---------- */
  function readouts(): void {
    const { routing, cap, bal } = view;
    const N = s.N;
    const k = view.k;
    const balanced = (N * k) / s.E;
    const busy = Math.max(...routing.load);
    const loss = auxLoss(bal.f, bal.P, s.alpha);
    const totalSlots = N * k;

    stat('cap').textContent = String(cap.capacity);
    statSub('cap').textContent = `ceil(${s.cf.toFixed(2)} × ${N} × ${k} / ${s.E})`;
    stat('busy').textContent = `${busy} ${busy === 1 ? 'token' : 'tokens'}`;
    statSub('busy').textContent = `balanced would be ${trim(balanced)}`;
    stat('drop').textContent = `${cap.droppedAssignments} of ${totalSlots}`;
    statSub('drop').textContent = `${cap.droppedTokens} ${cap.droppedTokens === 1 ? 'token' : 'tokens'} lost every expert`;
    stat('drop').classList.toggle('warn', cap.droppedAssignments > 0);
    stat('loss').textContent = fx(loss, 5);
    statSub('loss').textContent = `minimum ${fx(s.alpha, 5)}`;

    out('alpha').textContent = s.alpha.toFixed(3);
    out('E').textContent = String(s.E);
    out('sum').textContent = fx(bal.raw / s.E, 5);
    out('loss').textContent = fx(loss, 5);
    out('ratio').textContent = `${fx(bal.raw, 3)}×`;
    out('steps').textContent = String(Math.max(0, history.length - 1));
    kHint.hidden = s.k !== s.E;

    plot.setLabel(
      `Router assignment matrix for ${N} tokens and ${s.E} experts, top-${k}. Busiest expert gets ${busy} tokens. Capacity is ${cap.capacity}. ${cap.droppedAssignments} of ${totalSlots} assignments are dropped. Auxiliary loss ${fx(loss, 5)}.`,
    );
    lossPlot.setLabel(`Auxiliary loss over ${Math.max(0, history.length - 1)} training steps, from ${fx(history[0] * s.alpha, 5)} to ${fx(history[history.length - 1] * s.alpha, 5)}. Minimum ${fx(s.alpha, 5)}.`);
    plotHost.tabIndex = plotHost.scrollWidth > plotHost.clientWidth + 1 ? 0 : -1;
  }

  function tables(): void {
    if (!details.open) return;
    const { routing, cap, bal } = view;
    let h = `<table class="table"><caption class="sr-only">Per expert: tokens routed, share of routing slots, mean router probability and dropped assignments</caption><thead><tr><th scope="col">Expert</th><th scope="col" class="r">Routed</th><th scope="col" class="r">f</th><th scope="col" class="r">P</th><th scope="col" class="r">f × P</th><th scope="col" class="r">Dropped</th></tr></thead><tbody>`;
    for (let e = 0; e < s.E; e++) {
      h += `<tr><th scope="row">E${e + 1}</th><td class="r mono">${routing.load[e]}</td><td class="r mono">${fx(bal.f[e], 3)}</td><td class="r mono">${fx(bal.P[e], 3)}</td><td class="r mono">${fx(bal.f[e] * bal.P[e], 4)}</td><td class="r mono">${cap.droppedLoad[e]}</td></tr>`;
    }
    h += `</tbody></table>`;
    expertTable.innerHTML = h;
    let t = `<table class="table"><caption class="sr-only">Per token: kind, chosen experts with gate weights, and whether they were kept</caption><thead><tr><th scope="col">Token</th><th scope="col">Kind</th><th scope="col">Chosen experts and gate weights</th></tr></thead><tbody>`;
    tokens.forEach((tok, i) => {
      const picks = routing.picks[i].experts
        .map((e, slot) => `E${e + 1} ${routing.picks[i].gates[slot].toFixed(2)}${cap.kept[i][slot] ? '' : ' (dropped)'}`)
        .join(', ');
      t += `<tr><th scope="row" class="mono">${esc(tok.label)}</th><td>${CLUSTERS[tok.cluster].name}</td><td class="mono">${picks}</td></tr>`;
    });
    t += `</tbody></table>`;
    tokenTable.innerHTML = t;
  }

  function render(): void {
    view = compute();
    if (history.length === 0) history = [view.bal.raw];
    plot.update();
    lossPlot.update();
    readouts();
    tables();
  }

  /* ---------- announcements ---------- */
  let summaryTimer = 0;
  function announceSettings(): void {
    window.clearTimeout(summaryTimer);
    summaryTimer = window.setTimeout(() => {
      const { cap, bal, routing } = view;
      summary.textContent = `${s.N} tokens, ${s.E} experts, top-${view.k}. Busiest expert ${Math.max(...routing.load)} tokens. Capacity ${cap.capacity}. ${cap.droppedAssignments} dropped. Auxiliary loss ${fx(auxLoss(bal.f, bal.P, s.alpha), 5)}.`;
    }, 450);
  }

  /* ---------- training ---------- */
  function stopTraining(): void {
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    remaining = 0;
    runStart = null;
    trainBtn.removeAttribute('aria-busy');
  }

  function stepOnce(): void {
    trainStep(tokens, w, cfg(), defaultLr(s.E));
    history.push(balanceOf(route(tokens, w, cfg())).raw);
  }

  function finishTraining(): void {
    trainBtn.removeAttribute('aria-busy');
    if (!runStart) return;
    const busy = Math.max(...view.routing.load);
    const now = history[history.length - 1] * s.alpha;
    live.textContent = `Trained ${TRAIN_STEPS} steps. Auxiliary loss ${fx(runStart.loss * s.alpha, 5)} to ${fx(now, 5)}. Busiest expert ${runStart.busy} to ${busy} tokens. Dropped assignments ${view.cap.droppedAssignments}.`;
    runStart = null;
  }

  function loop(): void {
    raf = 0;
    stepOnce();
    remaining--;
    render();
    if (remaining > 0) raf = requestAnimationFrame(loop);
    else finishTraining();
  }

  trainBtn.addEventListener('click', () => {
    if (!runStart) runStart = { loss: history[history.length - 1], busy: Math.max(...view.routing.load) };
    remaining += TRAIN_STEPS;
    trainBtn.setAttribute('aria-busy', 'true');
    if (reducedMotion()) {
      while (remaining > 0) {
        stepOnce();
        remaining--;
      }
      render();
      finishTraining();
      return;
    }
    if (!raf) raf = requestAnimationFrame(loop);
  });

  need(root, '[data-moe-reset]').addEventListener('click', () => {
    stopTraining();
    w = cloneRouter(base);
    history = [];
    render();
    live.textContent = `Router reset to its seeded weights. Auxiliary loss ${fx(auxLoss(view.bal.f, view.bal.P, s.alpha), 5)}.`;
  });

  /* ---------- controls ---------- */
  function readInputs(): { structural: boolean } {
    const prev = { ...s };
    s.N = Number(inp('n').value);
    s.E = Number(inp('e').value);
    inp('k').max = String(Math.min(4, s.E));
    s.k = Math.min(Number(inp('k').value), Math.min(4, s.E));
    inp('k').value = String(s.k);
    s.noise = Number(inp('noise').value);
    s.cf = Number(inp('cf').value);
    s.alpha = Number(inp('alpha').value);
    val('n').textContent = String(s.N);
    val('e').textContent = String(s.E);
    val('k').textContent = String(s.k);
    val('noise').textContent = s.noise === 0 ? 'off' : s.noise.toFixed(2);
    val('cf').textContent = s.cf.toFixed(2);
    val('alpha').textContent = s.alpha.toFixed(3);
    return { structural: s.N !== prev.N || s.E !== prev.E || s.k !== prev.k || s.noise !== prev.noise };
  }

  function rebuild(): void {
    stopTraining();
    tokens = makeTokens(s.seed, s.N);
    base = makeRouter(s.seed, s.E);
    w = cloneRouter(base);
    history = [];
  }

  const apply = frameThrottle(() => {
    const { structural } = readInputs();
    if (structural) rebuild();
    render();
    announceSettings();
  });
  for (const k of ['n', 'e', 'k', 'noise', 'cf', 'alpha']) inp(k).addEventListener('input', apply);

  need(root, '[data-moe-newtokens]').addEventListener('click', () => {
    s.seed += 1;
    out('seed').textContent = String(s.seed);
    readInputs();
    rebuild();
    render();
    live.textContent = `New tokens and router weights from seed ${s.seed}.`;
  });

  /* ---------- cell inspector ---------- */
  let hover: { t: number; e: number } | null = null;
  const showHover = () => {
    plot.svg.querySelector('.hover')?.remove();
    if (hover && hover.t < s.N && hover.e < s.E) plot.svg.insertAdjacentHTML('beforeend', hoverRect(geo, hover.t, hover.e));
  };
  plot.afterDraw = showHover;
  const cellInfo = (e: PointerEvent | MouseEvent) => {
    const r = plot.svg.getBoundingClientRect();
    const c = cellAt(geo, s.N, s.E, e.clientX - r.left, e.clientY - r.top);
    if (!c) return;
    hover = c;
    showHover();
    inspect.textContent = describeCell(view, c.t, c.e);
  };
  plotHost.addEventListener('pointermove', cellInfo);
  plotHost.addEventListener('click', cellInfo);
  plotHost.addEventListener('pointerleave', () => {
    hover = null;
    showHover();
  });
  details.addEventListener('toggle', tables);

  /* ---------- active versus total parameters ---------- */
  const par = (k: string) => need<HTMLInputElement>(root, `[data-par="${k}"]`);
  const unitSel = need<HTMLSelectElement>(root, '[data-par-unit]');
  const pout = (k: string) => need(root, `[data-par-out="${k}"]`);
  const seg = (k: string) => need(root, `[data-par-seg="${k}"]`);
  const sentence = need(root, '[data-par-sentence]');

  function calc(): void {
    const unit = unitSel.value;
    const pos = (el: HTMLInputElement) => (Number.isFinite(Number(el.value)) ? Math.max(0, Number(el.value)) : 0);
    const shared = pos(par('shared'));
    const per = pos(par('expert'));
    const E = Math.max(1, Math.round(pos(par('e'))));
    par('k').max = String(E);
    const k = clamp(Math.round(pos(par('k'))), 1, E);
    const r = moeParams({ shared, perExpert: per, experts: E, topK: k });
    pout('total').textContent = `${num(r.total)} ${unit}`;
    pout('active').textContent = `${num(r.active)} ${unit}`;
    pout('frac').textContent = `${(r.fraction * 100).toFixed(1)}%`;
    const bytes = r.total * (unit === 'B' ? 1e9 : 1e6) * 2;
    pout('mem').textContent = `${num(bytes / 1e9, 2)} GB`;
    const tot = r.total || 1;
    seg('shared').style.width = `${(shared / tot) * 100}%`;
    seg('active').style.width = `${((k * per) / tot) * 100}%`;
    seg('idle').style.width = `${(((E - k) * per) / tot) * 100}%`;
    sentence.textContent =
      r.total > 0
        ? `Each token uses ${num(r.active)} ${unit} of ${num(r.total)} ${unit}, so compute per token is about ${(r.fraction * 100).toFixed(0)}% of a dense model that holds all of it. All ${num(r.total)} ${unit} still sit in memory.`
        : 'Enter a parameter count to see the totals.';
  }
  for (const k of ['shared', 'expert', 'e', 'k']) par(k).addEventListener('input', calc);
  unitSel.addEventListener('change', calc);

  readInputs();
  render();
  calc();
}
