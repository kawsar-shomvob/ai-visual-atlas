// Next-token sampling lab: DOM code. The maths is in logic.ts.
import { url } from '../../lib/url';
import {
  argmax,
  entropyBits,
  fmtBits,
  fmtP,
  fullVocabProbs,
  mulberry32,
  runPipeline,
  sampleMany,
  viewToken,
  type PipelineResult,
  type SamplingData,
} from './logic';

const DATA_URL = url('/data/sampling/gpt2-next-token.json');
const MAX_CHIPS = 40;
const HIST_ROWS = 12;

interface UI {
  prompt: number;
  temperature: number;
  topK: number;
  topKOn: boolean;
  topP: number;
  topPOn: boolean;
  minP: number;
  minPOn: boolean;
  rows: number;
  seed: number;
  view: number;
}

const DEFAULTS: UI = {
  prompt: 0,
  temperature: 0.8,
  topK: 20,
  topKOn: true,
  topP: 0.9,
  topPOn: true,
  minP: 0.05,
  minPOn: false,
  rows: 20,
  seed: 42,
  view: 3,
};

const STAGE_NAMES = ['Softmax', 'Temperature', 'Top-k', 'Top-p', 'Min-p'];

const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** Token markup: a faint dot for a leading space, escaped control characters in a small tag. */
function tokHTML(t: string): string {
  const v = viewToken(t);
  const sp = v.space ? '<i class="sp" aria-hidden="true">\u00b7</i>' : '';
  const body = /^(\\[ntr])+$/.test(v.text) ? `<span class="esc">${esc(v.text)}</span>` : esc(v.text);
  return sp + body;
}

function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

export async function init(): Promise<void> {
  let data: SamplingData;
  try {
    const res = await fetch(DATA_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = (await res.json()) as SamplingData;
  } catch (err) {
    $('smp-status').innerHTML =
      `<b>Could not load the GPT-2 logits.</b> ${esc(String(err instanceof Error ? err.message : err))}. ` +
      `<button type="button" class="btn sm" id="smp-retry">Try again</button>`;
    $('smp-retry').addEventListener('click', () => {
      $('smp-status').textContent = 'Loading the GPT-2 logits.';
      void init();
    });
    return;
  }
  $('smp-status').hidden = true;
  start(data);
}

function start(data: SamplingData): void {
  const ui: UI = { ...DEFAULTS };
  const el = {
    prompts: $('smp-prompts'),
    t: $<HTMLInputElement>('smp-t'),
    tOut: $('smp-t-out'),
    k: $<HTMLInputElement>('smp-k'),
    kOut: $('smp-k-out'),
    kOn: $<HTMLInputElement>('smp-k-on'),
    p: $<HTMLInputElement>('smp-p'),
    pOut: $('smp-p-out'),
    pOn: $<HTMLInputElement>('smp-p-on'),
    m: $<HTMLInputElement>('smp-m'),
    mOut: $('smp-m-out'),
    mOn: $<HTMLInputElement>('smp-m-on'),
    rows: $('smp-rows'),
    reset: $('smp-reset'),
    prompt: $('smp-prompt'),
    tiles: $('smp-tiles'),
    stagePick: $('smp-stagepick'),
    table: $('smp-table'),
    fig: $('smp-fig1'),
    foot: $('smp-foot'),
    greedy: $('smp-greedy'),
    clear: $('smp-clear'),
    seed: $<HTMLInputElement>('smp-seed'),
    result: $('smp-result'),
    hist: $('smp-hist'),
    draws: $('smp-draws'),
  };
  const nTok = data.prompts[0].top.length;

  // Sampling state.
  let rng = mulberry32(ui.seed);
  let counts = new Array<number>(nTok).fill(0);
  let draws: number[] = [];
  let pick = -1;
  let result: PipelineResult;
  let cells: HTMLElement[][] = [];
  let rowEls: HTMLElement[] = [];
  let heads: HTMLElement[] = [];
  let tableKey = '';
  let raf = 0;
  let note = '';

  const schedule = () => {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      update();
    });
  };

  // ----- prompt list -----
  el.prompts.innerHTML = data.prompts
    .map(
      (p, i) =>
        `<label class="smp-opt"><input type="radio" name="smp-prompt" value="${i}"${i === ui.prompt ? ' checked' : ''}><span class="mono">${esc(p.text)}</span></label>`,
    )
    .join('');

  const clearSamples = (announce: boolean) => {
    const had = draws.length > 0 || pick >= 0;
    rng = mulberry32(ui.seed);
    counts = new Array<number>(nTok).fill(0);
    draws = [];
    pick = -1;
    note = announce && had ? 'Settings changed, so the samples were cleared.' : '';
  };

  // ----- controls -> state -----
  el.prompts.addEventListener('change', (e) => {
    const t = e.target as HTMLInputElement;
    if (t.name !== 'smp-prompt') return;
    ui.prompt = Number(t.value);
    clearSamples(true);
    schedule();
  });
  const bindRange = (input: HTMLInputElement, set: (v: number) => void) =>
    input.addEventListener('input', () => {
      set(Number(input.value));
      clearSamples(true);
      schedule();
    });
  bindRange(el.t, (v) => (ui.temperature = v));
  bindRange(el.k, (v) => (ui.topK = v));
  bindRange(el.p, (v) => (ui.topP = v));
  bindRange(el.m, (v) => (ui.minP = v));
  const bindCheck = (input: HTMLInputElement, set: (v: boolean) => void) =>
    input.addEventListener('change', () => {
      set(input.checked);
      clearSamples(true);
      schedule();
    });
  bindCheck(el.kOn, (v) => (ui.topKOn = v));
  bindCheck(el.pOn, (v) => (ui.topPOn = v));
  bindCheck(el.mOn, (v) => {
    ui.minPOn = v;
    if (!v && ui.view > 3) ui.view = 3;
  });
  el.rows.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-rows]');
    if (!b) return;
    ui.rows = Number(b.dataset.rows);
    schedule();
  });
  el.stagePick.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-view]');
    if (!b) return;
    ui.view = Number(b.dataset.view);
    schedule();
  });
  el.reset.addEventListener('click', () => {
    Object.assign(ui, DEFAULTS);
    (el.prompts.querySelector<HTMLInputElement>(`input[value="${ui.prompt}"]`) as HTMLInputElement).checked = true;
    el.t.value = String(ui.temperature);
    el.k.value = String(ui.topK);
    el.p.value = String(ui.topP);
    el.m.value = String(ui.minP);
    el.seed.value = String(ui.seed);
    clearSamples(false);
    schedule();
  });

  // ----- sampling actions -----
  const finalProbs = () => result.final;

  el.greedy.addEventListener('click', () => {
    pick = argmax(finalProbs());
    const p = finalProbs()[pick];
    note =
      `Greedy takes <mark>${tokHTML(data.prompts[ui.prompt].top[pick].token)}</mark> with probability ${fmtP(p)}. ` +
      'It never changes with temperature, top-k, top-p or min-p, because none of them remove the top token.';
    schedule();
  });
  document.querySelectorAll<HTMLButtonElement>('.smp-actions [data-n]').forEach((b) =>
    b.addEventListener('click', () => {
      const n = Number(b.dataset.n);
      const run = sampleMany(finalProbs(), n, rng);
      run.counts.forEach((c, i) => (counts[i] += c));
      draws.push(...run.draws);
      const p = finalProbs();
      if (n === 1) {
        pick = run.draws[0];
        note = `Sampled <mark>${tokHTML(data.prompts[ui.prompt].top[pick].token)}</mark>, which had probability ${fmtP(p[pick])}.`;
      } else {
        pick = -1;
        const top = argmax(run.counts);
        const total = draws.length;
        note =
          `Drew ${n.toLocaleString('en-US')} ${total === n ? 'tokens' : `more tokens, ${total.toLocaleString('en-US')} in total`}. ` +
          `Most often <mark>${tokHTML(data.prompts[ui.prompt].top[top].token)}</mark>, ${run.counts[top].toLocaleString('en-US')} times in this batch.`;
      }
      schedule();
    }),
  );
  el.clear.addEventListener('click', () => {
    clearSamples(false);
    note = 'Samples cleared. The seed starts again.';
    schedule();
  });
  el.seed.addEventListener('input', () => {
    const v = Math.floor(Number(el.seed.value));
    if (!Number.isFinite(v) || v < 0) return;
    ui.seed = Math.min(v, 999999);
    clearSamples(false);
    note = '';
    schedule();
  });

  // ----- table skeleton and in-place updates (so bars can animate) -----
  function buildTable(nStages: number, shown: number) {
    const prompt = data.prompts[ui.prompt];
    let h = `<table class="smp-table" data-view="${ui.view}"><caption class="sr-only">Probability of each of the ${shown} most likely tokens at each stage of the sampling pipeline</caption>`;
    h += '<colgroup><col class="tk">' + Array.from({ length: nStages }, (_, s) => `<col data-stage="${s}">`).join('') + '</colgroup><thead><tr><th scope="col"><span class="sr-only">Token</span></th>';
    for (let s = 0; s < nStages; s++) {
      h += `<th scope="col" data-stage="${s}"><div class="smp-sh"><span class="smp-sn">${s + 1}</span><span class="smp-st">${STAGE_NAMES[s]}</span><span class="smp-sf"></span><span class="smp-sk"></span></div></th>`;
    }
    h += '</tr></thead><tbody>';
    for (let r = 0; r < shown; r++) {
      h += `<tr data-r="${r}"><th scope="row" class="smp-tk mono" title="Token id ${prompt.top[r].id}">${tokHTML(prompt.top[r].token)}</th>`;
      for (let s = 0; s < nStages; s++) {
        h += `<td class="smp-c" data-stage="${s}"><div class="smp-cell"><span class="smp-bar" aria-hidden="true"><i></i></span><span class="smp-num"></span></div></td>`;
      }
      h += '</tr>';
    }
    if (shown < prompt.top.length) {
      h += `<tr class="rest"><th scope="row" class="smp-tk">+ ${prompt.top.length - shown} more</th>`;
      for (let s = 0; s < nStages; s++) {
        h += `<td class="smp-c rest" data-stage="${s}"><div class="smp-cell"><span class="smp-bar" aria-hidden="true"><i></i></span><span class="smp-num"></span></div></td>`;
      }
      h += '</tr>';
    }
    h += '</tbody></table>';
    el.table.innerHTML = h;
    const tbl = el.table.querySelector('table') as HTMLElement;
    heads = Array.from(tbl.querySelectorAll<HTMLElement>('thead th[data-stage] .smp-sh'));
    rowEls = Array.from(tbl.querySelectorAll<HTMLElement>('tbody tr'));
    cells = rowEls.map((tr) => Array.from(tr.querySelectorAll<HTMLElement>('td.smp-c')));
  }

  function update() {
    const prompt = data.prompts[ui.prompt];
    const logits = prompt.top.map((t) => t.logit);
    result = runPipeline(logits, {
      temperature: ui.temperature,
      topK: ui.topKOn ? ui.topK : null,
      topP: ui.topPOn ? ui.topP : null,
      minP: ui.minPOn ? ui.minP : null,
    });
    const nStages = ui.minPOn ? 5 : 4;
    const shown = Math.min(ui.rows, prompt.top.length);
    const stages = result.stages.slice(0, nStages);

    // Controls.
    el.tOut.textContent = ui.temperature.toFixed(2);
    el.kOut.textContent = ui.topKOn ? String(ui.topK) : 'Off';
    el.pOut.textContent = ui.topPOn ? ui.topP.toFixed(2) : 'Off';
    el.mOut.textContent = ui.minPOn ? ui.minP.toFixed(2) : 'Off';
    el.k.disabled = !ui.topKOn;
    el.p.disabled = !ui.topPOn;
    el.m.disabled = !ui.minPOn;
    el.kOn.checked = ui.topKOn;
    el.pOn.checked = ui.topPOn;
    el.mOn.checked = ui.minPOn;
    el.rows.querySelectorAll<HTMLButtonElement>('button[data-rows]').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.rows) === ui.rows)));

    // Prompt line.
    el.prompt.innerHTML = `${esc(prompt.text)}<span class="smp-next">next token</span>`;

    // Stage picker (small screens).
    if (ui.view >= nStages) ui.view = nStages - 1;
    el.stagePick.innerHTML = stages
      .map((_, s) => `<button type="button" data-view="${s}" aria-pressed="${s === ui.view}">${STAGE_NAMES[s]}</button>`)
      .join('');

    // Table structure.
    const key = `${ui.prompt}|${shown}|${nStages}`;
    if (key !== tableKey) {
      tableKey = key;
      buildTable(nStages, shown);
    }
    (el.table.querySelector('table') as HTMLElement).dataset.view = String(ui.view);

    // Headers.
    const formula = [
      'softmax(z)',
      `softmax(z \u00f7 ${ui.temperature.toFixed(2)})`,
      ui.topKOn ? `keep ${ui.topK} tokens` : 'off',
      ui.topPOn ? `keep until sum \u2265 ${ui.topP.toFixed(2)}` : 'off',
      ui.minPOn ? `keep p \u2265 ${ui.minP.toFixed(2)} \u00d7 top` : 'off',
    ];
    stages.forEach((st, s) => {
      const h = heads[s];
      h.classList.toggle('is-off', !st.active);
      (h.querySelector('.smp-sf') as HTMLElement).textContent = formula[s];
      (h.querySelector('.smp-sk') as HTMLElement).textContent = `${fmtBits(st.entropy)} bits \u00b7 ${st.kept} kept`;
    });

    // Cells. All bars share one scale.
    let maxP = 0;
    for (const st of stages) for (let r = 0; r < shown; r++) if (st.probs[r] > maxP) maxP = st.probs[r];
    const base = result.stages[1].probs;
    for (let r = 0; r < cells.length; r++) {
      const isRest = r >= shown;
      for (let s = 0; s < nStages; s++) {
        const td = cells[r][s];
        const st = stages[s];
        const bar = td.querySelector('i') as HTMLElement;
        const num = td.querySelector('.smp-num') as HTMLElement;
        let p: number;
        if (isRest) {
          p = 0;
          for (let i = shown; i < prompt.top.length; i++) p += st.probs[i];
          num.textContent = p > 0 ? fmtP(p) : '\u2013';
          td.classList.toggle('cut', p === 0);
          td.classList.toggle('off', !st.active && p > 0);
          continue;
        }
        p = st.probs[r];
        const cut = p === 0;
        td.classList.toggle('cut', cut);
        td.classList.toggle('off', !st.active && !cut);
        bar.style.setProperty('--w', String(maxP > 0 ? (cut ? base[r] : p) / maxP : 0));
        num.innerHTML = cut ? '<span aria-hidden="true">\u2013</span><span class="sr-only">removed</span>' : fmtP(p);
      }
      rowEls[r].classList.toggle('is-pick', r === pick);
    }

    // Tiles.
    const final = result.final;
    const H0 = result.stages[0].entropy;
    const Hf = entropyBits(final);
    const keptFinal = final.filter((v) => v > 0).length;
    const top = argmax(final);
    const share = fullVocabProbs(prompt).reduce((a, b) => a + b, 0);
    el.tiles.innerHTML =
      `<div class="smp-tile"><dt>Entropy</dt><dd>${fmtBits(H0)} \u2192 ${fmtBits(Hf)} <small>bits</small></dd><dd class="smp-hint">Like choosing among about ${(2 ** Hf).toFixed(1)} equally likely tokens.</dd></div>` +
      `<div class="smp-tile"><dt>Tokens kept</dt><dd>${keptFinal} <small>of ${prompt.top.length}</small></dd><dd class="smp-hint">Only these can be sampled.</dd></div>` +
      `<div class="smp-tile"><dt>Top token</dt><dd><span class="mono">${tokHTML(prompt.top[top].token)}</span> ${fmtP(final[top])}</dd><dd class="smp-hint">It was ${fmtP(result.stages[0].probs[top])} before the settings.</dd></div>` +
      `<div class="smp-tile"><dt>Held by these 50 tokens</dt><dd>${(share * 100).toFixed(0)}% <small>of all</small></dd><dd class="smp-hint">The full vocabulary has ${data.meta.vocab_size.toLocaleString('en-US')} tokens.</dd></div>`;

    el.fig.innerHTML = `<b>Fig. 1</b> The same distribution at each stage. Bars share one scale. A dashed outline marks a removed token`;
    el.foot.innerHTML =
      `GPT-2 small, computed by <code>${esc(data.meta.script)}</code> on ${esc(data.meta.generated)}. The table shows the ${shown} most likely of the ${prompt.top.length} kept tokens. ` +
      `Every distribution on this page is renormalised over those ${prompt.top.length} tokens.`;

    renderSamples(prompt.top.map((t) => t.token), final);
  }

  function renderSamples(tokens: string[], final: number[]) {
    el.result.innerHTML = note || '<span class="smp-empty">Press a button to choose a token from the distribution above.</span>';

    const total = draws.length;
    const order = final.map((_, i) => i).filter((i) => final[i] > 0).sort((a, b) => final[b] - final[a] || a - b);
    const shownRows = order.slice(0, HIST_ROWS);
    const restIdx = order.slice(HIST_ROWS);
    const freq = (i: number) => (total > 0 ? counts[i] / total : 0);
    const scale = Math.max(1e-9, ...shownRows.map((i) => Math.max(final[i], freq(i))));
    let rows = '';
    for (const i of shownRows) {
      rows +=
        `<div class="smp-hr${i === pick ? ' is-pick' : ''}"><span class="mono">${tokHTML(tokens[i])}</span>` +
        `<span class="smp-track" aria-hidden="true"><i style="--w:${(freq(i) / scale).toFixed(4)}"></i><b style="--t:${(final[i] / scale).toFixed(4)}"></b></span>` +
        `<span class="smp-hn smp-cnt">${total > 0 ? counts[i].toLocaleString('en-US') : '\u2013'}</span><span class="smp-hn">${total > 0 ? `<b>${freq(i).toFixed(3)}</b>` : '\u2013'}</span><span class="smp-hn">${fmtP(final[i])}</span></div>`;
    }
    if (restIdx.length > 0) {
      const pRest = restIdx.reduce((a, i) => a + final[i], 0);
      const cRest = restIdx.reduce((a, i) => a + counts[i], 0);
      rows += `<div class="smp-hr"><span class="mono muted">+ ${restIdx.length} more</span><span></span><span class="smp-hn smp-cnt">${total > 0 ? cRest.toLocaleString('en-US') : '\u2013'}</span><span class="smp-hn">${total > 0 ? `<b>${(cRest / total).toFixed(3)}</b>` : '\u2013'}</span><span class="smp-hn">${fmtP(pRest)}</span></div>`;
    }
    el.hist.innerHTML =
      `<div class="smp-hist" role="group" aria-label="Observed sample frequency against probability for each kept token">` +
      `<div class="smp-hh"><span>Token</span><span>Samples drawn: ${total.toLocaleString('en-US')}</span><span class="smp-cnt">Count</span><span>Freq.</span><span>p</span></div>${rows}</div>` +
      `<p class="fig"><b>Fig. 2</b> Sample frequencies against the probabilities after all settings</p>` +
      `<div class="smp-key"><span><i class="k-bar"></i>observed frequency</span><span><i class="k-tick"></i>probability</span></div>`;

    if (total === 0) {
      el.draws.innerHTML = '';
    } else {
      const chips = draws
        .slice(0, MAX_CHIPS)
        .map((i) => `<li>${tokHTML(tokens[i])}</li>`)
        .join('');
      const more = total > MAX_CHIPS ? `<li class="more">+ ${(total - MAX_CHIPS).toLocaleString('en-US')} more</li>` : '';
      el.draws.innerHTML = `<p class="small muted">Sampled tokens, in order${total > MAX_CHIPS ? ` (first ${MAX_CHIPS})` : ''}</p><ol class="smp-draws-list" aria-label="Sampled tokens">${chips}${more}</ol>`;
    }
  }

  el.t.value = String(ui.temperature);
  el.k.value = String(ui.topK);
  el.p.value = String(ui.topP);
  el.m.value = String(ui.minP);
  el.seed.value = String(ui.seed);
  update();
}
