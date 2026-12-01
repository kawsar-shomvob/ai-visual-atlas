import {
  DTYPES, GPU_SIZES_GB, countParams, fmtBytes, fmtContext, fmtCount, kvBytesPerToken, kvCacheBytes, parseConfig, parseModelId,
  type Json, type Spec,
} from './logic';

const PRESETS = ['gpt2', 'Qwen/Qwen3-0.6B', 'mistralai/Mistral-7B-v0.1', 'Qwen/Qwen3-30B-A3B', 'openai/gpt-oss-20b', 'deepseek-ai/DeepSeek-V3'];
const CONTEXTS = Array.from({ length: 11 }, (_, i) => 1024 * 2 ** i); // 1K to 1M
const BATCHES = [1, 2, 4, 8, 16, 32, 64, 128];

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const nf = new Intl.NumberFormat('en-US');
const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

let spec: Spec | null = null;
let modelName = '';

export function init() {
  const form = $<HTMLFormElement>('[data-form]');
  const input = $<HTMLInputElement>('[data-id]');
  const status = $('[data-status]');
  const presets = $('[data-presets]');
  const paste = $<HTMLTextAreaElement>('[data-paste]');
  const ctxIn = $<HTMLInputElement>('[data-ctx]');
  const batchIn = $<HTMLInputElement>('[data-batch]');
  const wDtype = $<HTMLSelectElement>('[data-wdtype]');
  const kvDtype = $<HTMLSelectElement>('[data-kvdtype]');

  presets.replaceChildren(
    ...PRESETS.map((id) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip';
      b.textContent = id;
      b.addEventListener('click', () => { input.value = id; load(id); });
      return b;
    }),
  );
  for (const d of DTYPES) {
    wDtype.add(new Option(`${d.label} (${d.bytes} B)`, String(d.bytes), d.id === 'bf16', d.id === 'bf16'));
    kvDtype.add(new Option(`${d.label} (${d.bytes} B)`, String(d.bytes), d.id === 'bf16', d.id === 'bf16'));
  }
  ctxIn.max = String(CONTEXTS.length - 1);
  ctxIn.value = '3';
  batchIn.max = String(BATCHES.length - 1);
  batchIn.value = '0';

  async function load(id: string) {
    const clean = parseModelId(id);
    if (!clean) { fail('That is not a model ID. Use owner/name, or paste a huggingface.co link.'); return; }
    status.textContent = `Loading ${clean}…`;
    try {
      const res = await fetch(`https://huggingface.co/${clean}/resolve/main/config.json`);
      // Hugging Face answers 401 for gated, private and misspelled repos alike, so the message covers all three.
      if (res.status === 401 || res.status === 403 || res.status === 404) throw new Error(`Hugging Face did not return a config for ${clean}. The model may be gated, private or misspelled. For a gated model, open it on Hugging Face, copy config.json and paste it below.`);
      if (!res.ok) throw new Error(`Hugging Face returned ${res.status}.`);
      use(await res.json(), clean);
      status.textContent = `Loaded ${clean}`;
    } catch (e) {
      fail(e instanceof TypeError ? 'Could not reach huggingface.co. Check your connection, or paste the config below.' : (e as Error).message);
    }
  }

  function fail(msg: string) {
    status.textContent = msg;
  }

  function use(raw: Json, name: string) {
    try {
      spec = parseConfig(raw);
      modelName = name;
      render();
    } catch (e) {
      fail((e as Error).message);
    }
  }

  form.addEventListener('submit', (e) => { e.preventDefault(); load(input.value); });
  $('[data-parse]').addEventListener('click', () => {
    try {
      use(JSON.parse(paste.value), 'Pasted config');
      status.textContent = 'Loaded the pasted config';
    } catch {
      fail('That text is not valid JSON.');
    }
  });
  for (const el of [ctxIn, batchIn, wDtype, kvDtype]) el.addEventListener('input', () => spec && render());
  window.addEventListener('resize', () => spec && render());
  new MutationObserver(() => spec && render()).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  load(input.value);

  function render() {
    if (!spec) return;
    const s = spec;
    const ctx = CONTEXTS[Number(ctxIn.value)];
    const batch = BATCHES[Number(batchIn.value)];
    const wBytes = Number(wDtype.value);
    const kvBytes = Number(kvDtype.value);
    $('[data-ctx-out]').textContent = fmtContext(ctx);
    $('[data-batch-out]').textContent = String(batch);

    const p = countParams(s);
    $('[data-out]').hidden = false;
    $('[data-empty]').hidden = true;
    $('[data-summary]').innerHTML = summaryHtml(s, p);
    $('[data-arch]').innerHTML = archHtml(s);
    $('[data-strip]').innerHTML = stripHtml(s);
    $('[data-params]').innerHTML = paramsHtml(p);

    const kv = kvCacheBytes(s, ctx, batch, kvBytes);
    const kvMha = kvCacheBytes(s, ctx, batch, kvBytes, true);
    const weights = p.total * wBytes;
    const total = weights + kv;
    const perTok = kvBytesPerToken(s, kvBytes);
    const over = s.maxPositions && ctx > s.maxPositions;
    $('[data-memory]').innerHTML = `
      <dl class="figs">
        <div><dt>Weights</dt><dd class="big num">${fmtBytes(weights)}</dd></div>
        <div><dt>KV cache</dt><dd class="big num">${fmtBytes(kv)}</dd></div>
        <div><dt>Weights + KV</dt><dd class="big num">${fmtBytes(total)}</dd></div>
      </dl>
      <p class="small muted">${s.attention === 'MHA' ? 'This model uses plain multi-head attention, so the cache is as large as it can be.' : `With plain multi-head attention the cache would be ${fmtBytes(kvMha)}, which is ${(kvMha / Math.max(kv, 1)).toFixed(kvMha / kv >= 10 ? 0 : 1)} times larger.`}
      ${s.slidingWindow ? ` Sliding-window layers keep at most ${nf.format(s.slidingWindow)} tokens.` : ''}
      Full-attention layers add ${fmtBytes(perTok)} per token for one sequence.</p>
      ${over ? `<p class="small warn">This context is longer than the model's ${fmtContext(s.maxPositions!)} positions. Treat it as a what-if.</p>` : ''}
      <p class="fig"><b>Fig. 3</b> KV cache for one sequence as context grows (log scales)</p>
      <div class="chart" data-chart></div>
      <p class="fig"><b>Fig. 4</b> Does it fit on one GPU? Weights and KV cache only</p>
      <div class="fits">${GPU_SIZES_GB.map((g) => (total <= g * 1e9 ? `<span class="tag fit">${g} GB · fits</span>` : `<span class="tag nofit">${g} GB · too big</span>`)).join('')}</div>`;
    drawChart($('[data-chart]'), s, ctx, batch, kvBytes);
  }
}

function summaryHtml(s: Spec, p: ReturnType<typeof countParams>): string {
  const tags = [
    `<span class="tag">${s.attention}${s.attention === 'GQA' ? ` · ${s.kvHeads} KV heads` : ''}</span>`,
    s.moe ? `<span class="tag">MoE · ${s.moe.experts} experts · top-${s.moe.topK}</span>` : '',
    s.slidingWindow ? `<span class="tag">Sliding window ${nf.format(s.slidingWindow)}</span>` : '',
    `<span class="tag">${s.gated ? 'Gated MLP' : 'Plain MLP'}</span>`,
  ].join('');
  const warn = s.warnings.map((w) => `<p class="small warn">${esc(w)}</p>`).join('');
  return `
    <div class="sum-head">
      <div><h2 class="mid">${esc(modelName)}</h2><p class="muted small">${esc(s.architectures[0] ?? s.modelType)} · <span class="mono">${esc(s.modelType)}</span></p></div>
      <div class="tags">${tags}</div>
    </div>
    <dl class="figs">
      <div><dt>Parameters</dt><dd class="big num">${fmtCount(p.total)}</dd></div>
      ${s.moe ? `<div><dt>Active per token</dt><dd class="big num">${fmtCount(p.active)}</dd></div>` : ''}
      <div><dt>Layers</dt><dd class="big num">${nf.format(s.layers)}</dd></div>
      <div><dt>Hidden size</dt><dd class="big num">${nf.format(s.hidden)}</dd></div>
      <div><dt>Vocabulary</dt><dd class="big num">${nf.format(s.vocab)}</dd></div>
      ${s.maxPositions ? `<div><dt>Max positions</dt><dd class="big num">${fmtContext(s.maxPositions)}</dd></div>` : ''}
    </dl>${warn}`;
}

function archHtml(s: Spec): string {
  const heads = s.mla
    ? `MLA · ${s.heads} heads · KV latent ${s.mla.kvLora} + RoPE ${s.mla.qkRope}${s.mla.qLora ? ` · Q latent ${s.mla.qLora}` : ''}`
    : `${s.attention} · ${s.heads} query heads${s.kvHeads !== s.heads ? ` · ${s.kvHeads} KV heads` : ''} · head dim ${s.headDim}`;
  const attn = heads + (s.slidingWindow ? ` · sliding window ${nf.format(s.slidingWindow)} on some layers` : '');
  const mlp = s.moe
    ? `Mixture of experts · ${s.moe.experts} experts · top-${s.moe.topK} · expert width ${nf.format(s.moe.expertInter)}${s.moe.shared ? ` · + shared expert` : ''}`
    : `${s.gated ? 'Gated MLP' : 'MLP'}${s.activation ? ` (${esc(s.activation)})` : ''} · ${nf.format(s.hidden)} → ${nf.format(s.intermediate)} → ${nf.format(s.hidden)}`;
  const dense = s.moe && s.layerKinds.some((k) => k.mlp === 'dense') ? ` The first ${s.layerKinds.findIndex((k) => k.mlp === 'moe')} layers use a dense MLP of width ${nf.format(s.intermediate)}.` : '';
  return `
    <p class="fig"><b>Fig. 1</b> One forward pass, top to bottom</p>
    <ol class="stackviz">
      <li class="blk">Token embedding<span class="d">${nf.format(s.vocab)} × ${nf.format(s.hidden)}${s.learnedPositions ? ` + learned positions (${nf.format(s.learnedPositions)})` : ' · positions via RoPE or similar'}</span></li>
      <li class="rep">
        <span class="rep-label num">× ${s.layers} blocks</span>
        <ul>
          <li class="blk thin">${s.norm}</li>
          <li class="blk key">Attention<span class="d">${esc(attn)}</span></li>
          <li class="blk thin">Residual add</li>
          <li class="blk thin">${s.norm}</li>
          <li class="blk key">${s.moe ? 'Expert MLP' : 'MLP'}<span class="d">${esc(mlp)}</span></li>
          <li class="blk thin">Residual add</li>
        </ul>
      </li>
      <li class="blk thin">Final ${s.norm}</li>
      <li class="blk">Output head<span class="d">${s.tied ? 'Tied with the embedding matrix' : `Own matrix ${nf.format(s.hidden)} × ${nf.format(s.vocab)}`} · logits over ${nf.format(s.vocab)} tokens</span></li>
    </ol>${dense ? `<p class="small muted">${dense.trim()}</p>` : ''}`;
}

function stripHtml(s: Spec): string {
  const cell = (k: { attn: string; mlp: string }, i: number) =>
    `<span class="cell"><i class="a ${k.attn}" title="Layer ${i}: ${k.attn} attention, ${k.mlp} MLP"></i><i class="m ${k.mlp}"></i></span>`;
  const legend: string[] = [];
  if (s.layerKinds.some((k) => k.attn === 'sliding')) legend.push('<span><i class="a full"></i> full attention</span><span><i class="a sliding"></i> sliding window</span>');
  else legend.push('<span><i class="a full"></i> full attention on every layer</span>');
  if (s.moe && s.layerKinds.some((k) => k.mlp === 'dense')) legend.push('<span><i class="m dense"></i> dense MLP</span><span><i class="m moe"></i> expert MLP</span>');
  else if (s.moe) legend.push('<span><i class="m moe"></i> expert MLP on every layer</span>');
  else legend.push('<span><i class="m dense"></i> dense MLP on every layer</span>');
  return `<p class="fig"><b>Fig. 2</b> Layer by layer. Top bar is attention, bottom bar is MLP</p>
    <div class="strip" role="img" aria-label="Layer pattern: ${s.layers} layers">${s.layerKinds.map(cell).join('')}</div>
    <p class="legend small muted">${legend.join('')}</p>`;
}

function paramsHtml(p: ReturnType<typeof countParams>): string {
  const parts = p.parts.filter((x) => x.total > 0);
  const bar = parts.map((x) => `<span class="seg-${x.key}" style="width:${Math.max(0.6, (x.total / p.total) * 100)}%" title="${x.label}: ${fmtCount(x.total)}"></span>`).join('');
  const rows = parts
    .map((x) => `<tr><td><i class="sw seg-${x.key}"></i>${x.label}</td><td class="r num">${fmtCount(x.total)}</td><td class="r num">${((x.total / p.total) * 100).toFixed(1)}%</td><td class="r num">${x.active ? fmtCount(x.active) : 'lookup'}</td></tr>`)
    .join('');
  return `
    <p class="fig"><b>Fig. 5</b> Where the parameters are (estimated from the shapes)</p>
    <div class="pbar" role="img" aria-label="Parameter breakdown">${bar}</div>
    <div class="tscroll"><table class="table"><thead><tr><th>Part</th><th class="r">Parameters</th><th class="r">Share</th><th class="r">Active per token</th></tr></thead><tbody>${rows}
    <tr class="total"><td>Total</td><td class="r num">${fmtCount(p.total)}</td><td class="r num">100%</td><td class="r num">${fmtCount(p.active)}</td></tr></tbody></table></div>`;
}

function drawChart(host: HTMLElement, s: Spec, ctx: number, batch: number, kvBytes: number) {
  const W = Math.max(320, host.clientWidth || 600);
  const H = 240;
  const m = { l: 64, r: 12, t: 12, b: 30 };
  const xs = CONTEXTS;
  const actual = xs.map((c) => kvCacheBytes(s, c, batch, kvBytes) / 1e9);
  const mha = xs.map((c) => kvCacheBytes(s, c, batch, kvBytes, true) / 1e9);
  const same = actual.every((v, i) => Math.abs(v - mha[i]) < 1e-12);
  const all = [...actual, ...(same ? [] : mha)].filter((v) => v > 0);
  const yMin = Math.pow(10, Math.floor(Math.log10(Math.min(...all))));
  const yMax = Math.pow(10, Math.ceil(Math.log10(Math.max(...all))));
  const lx = (c: number) => m.l + ((Math.log2(c) - 10) / 10) * (W - m.l - m.r);
  const ly = (v: number) => m.t + (1 - (Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin) || 1)) * (H - m.t - m.b);
  const path = (ys: number[]) => ys.map((v, i) => `${i ? 'L' : 'M'}${lx(xs[i]).toFixed(1)},${ly(v).toFixed(1)}`).join('');
  const yTicks: number[] = [];
  for (let v = yMin; v <= yMax * 1.0001; v *= 10) yTicks.push(v);
  const xTicks = [1024, 4096, 16384, 65536, 262144, 1048576];
  const fmtY = (v: number) => (v >= 1000 ? `${v / 1000} TB` : v >= 1 ? `${v} GB` : v >= 0.001 ? `${+(v * 1000).toPrecision(3)} MB` : `${+(v * 1e6).toPrecision(3)} KB`);
  const cur = kvCacheBytes(s, ctx, batch, kvBytes) / 1e9;
  const maxPos = s.maxPositions && s.maxPositions >= 1024 && s.maxPositions <= 1048576 ? s.maxPositions : 0;

  host.innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="KV cache size against context length">
    ${yTicks.map((v) => `<line x1="${m.l}" x2="${W - m.r}" y1="${ly(v)}" y2="${ly(v)}" class="grid"/><text x="${m.l - 6}" y="${ly(v) + 4}" text-anchor="end" class="ax">${fmtY(v)}</text>`).join('')}
    ${xTicks.map((c) => `<line x1="${lx(c)}" x2="${lx(c)}" y1="${m.t}" y2="${H - m.b}" class="grid"/><text x="${lx(c)}" y="${H - 10}" text-anchor="middle" class="ax">${fmtContext(c)}</text>`).join('')}
    ${maxPos ? `<line x1="${lx(maxPos)}" x2="${lx(maxPos)}" y1="${m.t}" y2="${H - m.b}" class="maxpos"/><text x="${lx(maxPos) - 4}" y="${m.t + 10}" text-anchor="end" class="ax">trained to ${fmtContext(maxPos)}</text>` : ''}
    ${same ? '' : `<path d="${path(mha)}" class="line mha"/>`}
    <path d="${path(actual)}" class="line actual"/>
    <circle cx="${lx(ctx)}" cy="${ly(cur)}" r="5" class="dot"/>
  </svg>
  <p class="legend small muted"><span><i class="ln actual"></i> this model</span>${same ? '' : '<span><i class="ln mha"></i> if every head kept its own K and V</span>'}<span><i class="dotkey"></i> your context and batch</span></p>`;
}
