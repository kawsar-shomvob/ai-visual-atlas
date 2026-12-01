/**
 * Model viewer logic. Pure functions, no DOM.
 * Input is a Hugging Face `config.json`. Output is an architecture summary, an estimated
 * parameter count, and the KV-cache size at a given context length.
 *
 * Norm and bias terms are ignored. The estimates are within about 1% for common decoder-only models.
 */

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Json = Record<string, any>;

export type AttentionKind = 'MHA' | 'MQA' | 'GQA' | 'MLA';
export interface LayerKind { attn: 'full' | 'sliding'; mlp: 'dense' | 'moe' }

export interface Spec {
  modelType: string;
  architectures: string[];
  known: boolean;
  hidden: number;
  layers: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  intermediate: number;
  vocab: number;
  tied: boolean;
  gated: boolean;
  maxPositions?: number;
  learnedPositions?: number;
  attention: AttentionKind;
  mla?: { qLora: number | null; kvLora: number; qkNope: number; qkRope: number; vHead: number };
  moe?: { experts: number; topK: number; expertInter: number; shared: number; sharedInter: number };
  slidingWindow?: number;
  layerKinds: LayerKind[];
  norm: 'RMSNorm' | 'LayerNorm' | 'Norm';
  activation?: string;
  warnings: string[];
}

const KNOWN = new Set([
  'gpt2', 'llama', 'mistral', 'mixtral', 'qwen2', 'qwen2_moe', 'qwen3', 'qwen3_moe', 'gemma', 'gemma2', 'gemma3', 'gemma3_text',
  'phi', 'phi3', 'olmo', 'olmo2', 'olmoe', 'deepseek_v2', 'deepseek_v3', 'gpt_oss', 'opt', 'gpt_neox', 'granite', 'smollm3', 'starcoder2',
]);
/** Families whose MLP has two matrices (up, down) instead of three (gate, up, down). */
const PLAIN_MLP = new Set(['gpt2', 'gpt_neo', 'gptj', 'gpt_neox', 'opt', 'bloom', 'falcon', 'phi', 'mpt', 'codegen', 'starcoder2']);

const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);

export function parseConfig(raw: Json): Spec {
  const warnings: string[] = [];
  // Multimodal models keep the language model inside a nested config.
  const c: Json = raw.text_config ?? raw.language_config ?? raw.llm_config ?? raw;
  if (c !== raw) warnings.push('Showing the text model inside a multimodal config.');
  if (raw.is_encoder_decoder || c.is_encoder_decoder) {
    throw new Error('This is an encoder-decoder model. The viewer supports decoder-only transformers.');
  }

  const modelType = String(c.model_type ?? raw.model_type ?? 'unknown');
  const hidden = num(c.hidden_size) ?? num(c.n_embd) ?? num(c.d_model);
  const layers = num(c.num_hidden_layers) ?? num(c.n_layer) ?? num(c.num_layers);
  const heads = num(c.num_attention_heads) ?? num(c.n_head);
  if (!hidden || !layers || !heads) {
    throw new Error('No hidden size, layer count or attention heads in this config. It may not be a transformer language model.');
  }

  const mla = num(c.kv_lora_rank)
    ? {
        qLora: num(c.q_lora_rank) ?? null,
        kvLora: num(c.kv_lora_rank)!,
        qkNope: num(c.qk_nope_head_dim) ?? 128,
        qkRope: num(c.qk_rope_head_dim) ?? 64,
        vHead: num(c.v_head_dim) ?? 128,
      }
    : undefined;

  const headDim = num(c.head_dim) ?? (mla ? mla.qkNope + mla.qkRope : Math.floor(hidden / heads));
  const kvHeads = mla ? heads : num(c.num_key_value_heads) ?? num(c.n_head_kv) ?? (c.multi_query ? 1 : heads);
  const attention: AttentionKind = mla ? 'MLA' : kvHeads === heads ? 'MHA' : kvHeads === 1 ? 'MQA' : 'GQA';

  const intermediate = num(c.intermediate_size) ?? num(c.n_inner) ?? num(c.d_ff) ?? 4 * hidden;
  const vocab = num(c.vocab_size) ?? 0;
  const tied = (c.tie_word_embeddings ?? raw.tie_word_embeddings ?? true) !== false; // Hugging Face default is tied
  const known = KNOWN.has(modelType);
  if (!known) warnings.push(`Unknown model type "${modelType}". The count assumes a standard gated MLP and may be off.`);
  const gated = !PLAIN_MLP.has(modelType);

  // Mixture of experts.
  const experts = num(c.n_routed_experts) ?? num(c.num_experts) ?? num(c.num_local_experts) ?? 0;
  const topK = num(c.num_experts_per_tok) ?? num(c.experts_per_token) ?? num(c.num_experts_per_token) ?? 1;
  const expertInter = num(c.moe_intermediate_size) ?? intermediate;
  const shared = num(c.n_shared_experts) ?? 0;
  const sharedInter = num(c.shared_expert_intermediate_size) ?? (shared ? expertInter * shared : 0);
  const moe = experts > 0 ? { experts, topK, expertInter, shared: shared || (num(c.shared_expert_intermediate_size) ? 1 : 0), sharedInter } : undefined;

  const firstDense = num(c.first_k_dense_replace);
  const isMoe = (i: number): boolean => {
    if (!moe) return false;
    if (firstDense !== undefined) return i >= firstDense && i % (num(c.moe_layer_freq) ?? 1) === 0;
    if (Array.isArray(c.mlp_only_layers) && c.mlp_only_layers.includes(i)) return false;
    const step = num(c.decoder_sparse_step);
    return step ? (i + 1) % step === 0 : true;
  };

  // Sliding-window attention.
  const window = num(c.sliding_window);
  const types: unknown = c.layer_types;
  const useWindow = window !== undefined && (c.use_sliding_window === undefined ? true : Boolean(c.use_sliding_window));
  const maxWindowLayers = num(c.max_window_layers) ?? 0;
  const layerKinds: LayerKind[] = Array.from({ length: layers }, (_, i) => {
    let attn: LayerKind['attn'] = 'full';
    if (Array.isArray(types)) attn = String(types[i] ?? '').includes('sliding') ? 'sliding' : 'full';
    else if (useWindow) attn = c.use_sliding_window === true && i < maxWindowLayers ? 'full' : 'sliding';
    return { attn, mlp: isMoe(i) ? 'moe' : 'dense' };
  });
  const anySliding = layerKinds.some((k) => k.attn === 'sliding');

  const norm = c.rms_norm_eps !== undefined ? 'RMSNorm' : c.layer_norm_epsilon !== undefined || c.layer_norm_eps !== undefined ? 'LayerNorm' : 'Norm';

  return {
    modelType,
    architectures: Array.isArray(raw.architectures) ? raw.architectures.map(String) : [],
    known,
    hidden, layers, heads, kvHeads, headDim, intermediate, vocab, tied, gated,
    maxPositions: num(c.max_position_embeddings) ?? num(c.n_positions),
    learnedPositions: modelType === 'gpt2' || modelType === 'opt' ? num(c.n_positions) ?? num(c.max_position_embeddings) : undefined,
    attention, mla, moe,
    slidingWindow: anySliding ? window : undefined,
    layerKinds, norm,
    activation: typeof c.hidden_act === 'string' ? c.hidden_act : typeof c.activation_function === 'string' ? c.activation_function : undefined,
    warnings,
  };
}

// ---------- parameters ----------

export interface ParamPart { key: 'embed' | 'attn' | 'dense' | 'moe' | 'head'; label: string; total: number; active: number }
export interface Params { total: number; active: number; parts: ParamPart[] }

export function attentionParams(s: Spec): number {
  if (s.mla) {
    const m = s.mla;
    const qk = m.qkNope + m.qkRope;
    const q = m.qLora ? s.hidden * m.qLora + m.qLora * s.heads * qk : s.hidden * s.heads * qk;
    const kv = s.hidden * (m.kvLora + m.qkRope) + m.kvLora * s.heads * (m.qkNope + m.vHead);
    const o = s.heads * m.vHead * s.hidden;
    return q + kv + o;
  }
  const q = s.hidden * s.heads * s.headDim;
  const kv = 2 * s.hidden * s.kvHeads * s.headDim;
  const o = s.heads * s.headDim * s.hidden;
  return q + kv + o;
}

export function countParams(s: Spec): Params {
  const mats = s.gated ? 3 : 2;
  const embed = s.vocab * s.hidden + (s.learnedPositions ?? 0) * s.hidden;
  const head = s.tied ? 0 : s.vocab * s.hidden;
  const attn = attentionParams(s) * s.layers;
  const denseLayers = s.layerKinds.filter((k) => k.mlp === 'dense').length;
  const moeLayers = s.layers - denseLayers;
  const dense = mats * s.hidden * s.intermediate * denseLayers;
  let moeTotal = 0;
  let moeActive = 0;
  if (s.moe && moeLayers > 0) {
    const e = s.moe;
    const router = s.hidden * e.experts;
    const shared = 3 * s.hidden * e.sharedInter;
    moeTotal = moeLayers * (e.experts * 3 * s.hidden * e.expertInter + router + shared);
    moeActive = moeLayers * (e.topK * 3 * s.hidden * e.expertInter + router + shared);
  }
  // Active: everything one token passes through. The input embedding is a lookup, so it is not counted.
  // The output projection is a matrix product, so it is counted once (tied weights count here).
  const unembed = s.tied ? s.vocab * s.hidden : head;
  const parts: ParamPart[] = [
    { key: 'embed', label: 'Embeddings', total: embed, active: 0 },
    { key: 'attn', label: 'Attention', total: attn, active: attn },
    { key: 'dense', label: 'Dense MLP', total: dense, active: dense },
    { key: 'moe', label: 'Expert MLP', total: moeTotal, active: moeActive },
    { key: 'head', label: 'Output head', total: head, active: unembed },
  ];
  const total = parts.reduce((a, p) => a + p.total, 0);
  const active = parts.reduce((a, p) => a + p.active, 0);
  return { total, active, parts };
}

// ---------- KV cache ----------

/** Bytes of K and V for one token in one full-attention layer. */
export function kvPerTokenLayer(s: Spec, bytes: number): number {
  return s.mla ? (s.mla.kvLora + s.mla.qkRope) * bytes : 2 * s.kvHeads * s.headDim * bytes;
}

/** What the same model would store with plain multi-head attention (every head keeps its own K and V). */
export function kvPerTokenLayerMHA(s: Spec, bytes: number): number {
  return s.mla ? s.heads * (s.mla.qkNope + s.mla.qkRope + s.mla.vHead) * bytes : 2 * s.heads * s.headDim * bytes;
}

export function kvCacheBytes(s: Spec, context: number, batch: number, bytes: number, mha = false): number {
  const per = mha ? kvPerTokenLayerMHA(s, bytes) : kvPerTokenLayer(s, bytes);
  let total = 0;
  for (const k of s.layerKinds) {
    const held = k.attn === 'sliding' && s.slidingWindow ? Math.min(context, s.slidingWindow) : context;
    total += held * per;
  }
  return total * batch;
}

/** KV bytes added by each new token, for a full-attention stack (the slope of the cache curve). */
export function kvBytesPerToken(s: Spec, bytes: number): number {
  return s.layerKinds.filter((k) => k.attn === 'full').length * kvPerTokenLayer(s, bytes);
}

// ---------- formatting and input ----------

export function fmtCount(n: number): string {
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e11 ? 0 : n >= 1e10 ? 1 : 2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(Math.round(n));
}

/** Decimal units: 1 GB = 10^9 bytes. */
export function fmtBytes(b: number): string {
  if (b >= 1e12) return `${(b / 1e12).toFixed(2)} TB`;
  if (b >= 1e9) return `${(b / 1e9).toFixed(b >= 1e11 ? 0 : b >= 1e10 ? 1 : 2)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(b >= 1e8 ? 0 : 1)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(0)} KB`;
  return `${Math.round(b)} B`;
}

export function fmtContext(n: number): string {
  if (n >= 1048576) return `${+(n / 1048576).toFixed(2)}M`;
  if (n >= 1024) return `${+(n / 1024).toFixed(n % 1024 ? 1 : 0)}K`;
  return String(n);
}

/** Accepts `owner/name`, `gpt2`, or a huggingface.co or hfviewer.com URL. Returns null if it is not a repo ID. */
export function parseModelId(input: string): string | null {
  let s = input.trim();
  s = s.replace(/^https?:\/\/(www\.)?(huggingface\.co|hfviewer\.com)\//i, '');
  s = s.replace(/[?#].*$/, '').replace(/\/(tree|blob|resolve)\/.*$/, '').replace(/\/+$/, '');
  return /^[\w.-]+(\/[\w.-]+)?$/.test(s) ? s : null;
}

export const DTYPES = [
  { id: 'fp32', label: 'FP32', bytes: 4 },
  { id: 'bf16', label: 'BF16 or FP16', bytes: 2 },
  { id: 'fp8', label: 'FP8 or INT8', bytes: 1 },
  { id: 'int4', label: '4-bit', bytes: 0.5 },
] as const;

export const GPU_SIZES_GB = [8, 16, 24, 48, 80, 141] as const;
