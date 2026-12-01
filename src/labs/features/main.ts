import { FEATURES_PER_LAYER, LAYERS, MODEL, PRESETS, apiUrl, fmtPercent, intensity, pageUrl, parseFeature, validate, visible, window as win, type FeatureView } from './logic';

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

export function init() {
  const layerSel = $<HTMLSelectElement>('[data-layer]');
  const indexIn = $<HTMLInputElement>('[data-index]');
  const status = $('[data-status]');
  const out = $('[data-out]');
  const presets = $('[data-presets]');

  for (let l = 0; l < LAYERS; l++) layerSel.add(new Option(`Layer ${l}`, String(l)));
  layerSel.value = '6';
  indexIn.value = '1234';
  indexIn.max = String(FEATURES_PER_LAYER - 1);

  presets.replaceChildren(
    ...PRESETS.map((p) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip';
      b.innerHTML = `${esc(p.label)} <span class="count mono">${p.layer}/${p.index}</span>`;
      b.addEventListener('click', () => { layerSel.value = String(p.layer); indexIn.value = String(p.index); load(); });
      return b;
    }),
  );

  let seq = 0;
  async function load() {
    const layer = Number(layerSel.value);
    const index = Number(indexIn.value);
    const bad = validate(layer, index);
    if (bad) { status.textContent = bad; return; }
    const mine = ++seq;
    status.textContent = `Asking neuronpedia.org for layer ${layer}, feature ${index}…`;
    try {
      const res = await fetch(apiUrl(layer, index));
      if (!res.ok) throw new Error(res.status === 404 ? 'Neuronpedia has no such feature.' : res.status === 429 ? 'Neuronpedia says too many requests. Wait a moment and try again.' : `Neuronpedia returned ${res.status}.`);
      const view = parseFeature({ ...(await res.json()), layer: `${layer}-res-jb`, index });
      if (mine !== seq) return;
      status.textContent = `Loaded layer ${layer}, feature ${index}`;
      render(view);
    } catch (e) {
      if (mine !== seq) return;
      status.textContent = e instanceof TypeError ? 'Could not reach neuronpedia.org. Check your connection and try again.' : (e as Error).message;
    }
  }

  function render(f: FeatureView) {
    out.hidden = false;
    $('[data-empty]').hidden = true;
    const top = f.examples[0]?.max ?? f.maxAct;
    const chips = (list: string[]) => (list.length ? list.map((t) => `<span class="tok">${esc(visible(t))}</span>`).join('') : '<span class="muted small">None listed</span>');
    const examples = f.examples.slice(0, 10).map((ex) => {
      const w = win(ex);
      const toks = w.tokens.map((t, i) => {
        const a = intensity(w.values[i], top);
        const cls = i === w.maxIdx ? ' peak' : '';
        return `<span class="t${cls}" style="--a:${a.toFixed(2)}" title="activation ${w.values[i].toFixed(2)}">${esc(visible(t))}</span>`;
      }).join('');
      return `<li><span class="num val">${ex.max.toFixed(1)}</span><span class="txt">${toks}</span></li>`;
    }).join('');
    out.innerHTML = `
      <section class="panel">
        <div class="head">
          <div><p class="mono small muted">${MODEL} · layer ${f.layer} · feature ${f.index}</p>
          <h2 class="desc">${f.descriptions.length ? esc(f.descriptions[0]) : 'No description yet'}</h2>
          ${f.descriptions.slice(1).map((d) => `<p class="muted">${esc(d)}</p>`).join('')}</div>
          <a class="btn sm" href="${pageUrl(f.layer, f.index)}" target="_blank" rel="noopener">Open on Neuronpedia ↗</a>
        </div>
        <dl class="figs">
          <div><dt>Strongest activation</dt><dd class="big num">${f.maxAct.toFixed(1)}</dd></div>
          <div><dt>Fires on</dt><dd class="big num">${fmtPercent(f.frac)}<span class="small muted"> of tokens</span></dd></div>
        </dl>
      </section>
      <section class="panel">
        <p class="fig"><b>Fig. 1</b> Top activating text. Shade shows activation; the outlined token is the strongest</p>
        <ol class="ex">${examples || '<li class="muted">No examples returned.</li>'}</ol>
      </section>
      <section class="panel">
        <p class="fig"><b>Fig. 2</b> Output effect: tokens this feature pushes up and down</p>
        <div class="two">
          <div><h3 class="small">Promotes</h3><div class="toks">${chips(f.promotes)}</div></div>
          <div><h3 class="small">Suppresses</h3><div class="toks">${chips(f.suppresses)}</div></div>
        </div>
      </section>`;
  }

  $('[data-form]').addEventListener('submit', (e) => { e.preventDefault(); load(); });
  $('[data-random]').addEventListener('click', () => {
    layerSel.value = String(Math.floor(Math.random() * LAYERS));
    indexIn.value = String(Math.floor(Math.random() * FEATURES_PER_LAYER));
    load();
  });
  load();
}
