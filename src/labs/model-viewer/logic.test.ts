import { describe, expect, it } from 'vitest';
import {
  attentionParams, countParams, fmtBytes, fmtCount, fmtContext, kvBytesPerToken, kvCacheBytes, kvPerTokenLayer, kvPerTokenLayerMHA, parseConfig, parseModelId,
} from './logic';
import gpt2 from './fixtures/gpt2.json';
import qwen06 from './fixtures/Qwen__Qwen3-0.6B.json';
import mistral from './fixtures/mistralai__Mistral-7B-v0.1.json';
import qwenMoe from './fixtures/Qwen__Qwen3-30B-A3B.json';
import deepseek from './fixtures/deepseek-ai__DeepSeek-V3.json';
import gptOss from './fixtures/openai__gpt-oss-20b.json';
import olmoe from './fixtures/allenai__OLMoE-1B-7B-0924.json';

const within = (got: number, want: number, tol: number) => Math.abs(got - want) / want <= tol;

describe('parseConfig', () => {
  it('reads GPT-2 (n_embd names, plain MLP, learned positions)', () => {
    const s = parseConfig(gpt2);
    expect([s.hidden, s.layers, s.heads, s.kvHeads]).toEqual([768, 12, 12, 12]);
    expect(s.attention).toBe('MHA');
    expect(s.gated).toBe(false);
    expect(s.intermediate).toBe(3072);
    expect(s.learnedPositions).toBe(1024);
  });
  it('detects GQA and ignores an unused sliding window (Qwen3)', () => {
    const s = parseConfig(qwen06);
    expect(s.attention).toBe('GQA');
    expect(s.kvHeads).toBe(8);
    expect(s.slidingWindow).toBeUndefined();
  });
  it('applies the sliding window to every Mistral layer', () => {
    const s = parseConfig(mistral);
    expect(s.slidingWindow).toBe(4096);
    expect(s.layerKinds.every((k) => k.attn === 'sliding')).toBe(true);
  });
  it('alternates full and sliding layers from layer_types (gpt-oss)', () => {
    const s = parseConfig(gptOss);
    const sliding = s.layerKinds.filter((k) => k.attn === 'sliding').length;
    expect(sliding).toBe(s.layers / 2);
    expect(s.moe?.experts).toBe(32);
    expect(s.moe?.topK).toBe(4);
  });
  it('detects MLA and a dense prefix (DeepSeek-V3)', () => {
    const s = parseConfig(deepseek);
    expect(s.attention).toBe('MLA');
    expect(s.layerKinds.slice(0, 3).every((k) => k.mlp === 'dense')).toBe(true);
    expect(s.layerKinds[3].mlp).toBe('moe');
    expect(s.moe?.experts).toBe(256);
  });
  it('rejects a config that is not a decoder-only transformer', () => {
    expect(() => parseConfig({ model_type: 'resnet' })).toThrow(/hidden size/i);
    expect(() => parseConfig({ is_encoder_decoder: true, d_model: 512 })).toThrow(/encoder-decoder/i);
  });
});

describe('countParams', () => {
  it('GPT-2 small is about 124M', () => {
    expect(within(countParams(parseConfig(gpt2)).total, 124_439_808, 0.01)).toBe(true);
  });
  it('Qwen3-0.6B is about 0.6B', () => {
    expect(within(countParams(parseConfig(qwen06)).total, 596_049_920, 0.03)).toBe(true);
  });
  it('Mistral 7B is about 7.24B', () => {
    expect(within(countParams(parseConfig(mistral)).total, 7_241_732_096, 0.01)).toBe(true);
  });
  it('Qwen3-30B-A3B is about 30.5B total and 3.3B active', () => {
    const p = countParams(parseConfig(qwenMoe));
    expect(within(p.total, 30.5e9, 0.02)).toBe(true);
    expect(within(p.active, 3.3e9, 0.1)).toBe(true);
  });
  it('DeepSeek-V3 is about 671B total and 37B active', () => {
    const p = countParams(parseConfig(deepseek));
    expect(within(p.total, 671e9, 0.03)).toBe(true);
    expect(within(p.active, 37e9, 0.06)).toBe(true);
  });
  it('gpt-oss-20b is about 21B total and 3.6B active', () => {
    const p = countParams(parseConfig(gptOss));
    expect(within(p.total, 21e9, 0.03)).toBe(true);
    expect(within(p.active, 3.6e9, 0.06)).toBe(true);
  });
  it('OLMoE is about 6.9B total and 1.3B active', () => {
    const p = countParams(parseConfig(olmoe));
    expect(within(p.total, 6.9e9, 0.03)).toBe(true);
    expect(within(p.active, 1.3e9, 0.1)).toBe(true);
  });
  it('parts add up to the total', () => {
    const p = countParams(parseConfig(deepseek));
    expect(p.parts.reduce((a, x) => a + x.total, 0)).toBe(p.total);
  });
});

describe('KV cache', () => {
  it('GQA stores 2 x kv_heads x head_dim x bytes per token per layer', () => {
    const s = parseConfig(qwen06); // 8 kv heads, head_dim 128
    expect(kvPerTokenLayer(s, 2)).toBe(2 * 8 * 128 * 2);
    expect(kvBytesPerToken(s, 2)).toBe(28 * 2 * 8 * 128 * 2); // 28 layers
  });
  it('GQA saves heads / kv_heads against full MHA', () => {
    const s = parseConfig(qwen06); // 16 heads, 8 kv heads
    expect(kvPerTokenLayerMHA(s, 2) / kvPerTokenLayer(s, 2)).toBe(2);
  });
  it('a sliding window caps the cache', () => {
    const s = parseConfig(mistral);
    const a = kvCacheBytes(s, 4096, 1, 2);
    const b = kvCacheBytes(s, 131072, 1, 2);
    expect(b).toBe(a);
  });
  it('MLA stores kv_lora_rank + rope dim per token, far less than MHA', () => {
    const s = parseConfig(deepseek);
    expect(kvPerTokenLayer(s, 2)).toBe((512 + 64) * 2);
    expect(kvPerTokenLayerMHA(s, 2) / kvPerTokenLayer(s, 2)).toBeGreaterThan(50);
  });
  it('scales linearly with batch and context for full attention', () => {
    const s = parseConfig(qwen06);
    expect(kvCacheBytes(s, 2000, 3, 2)).toBe(3 * kvCacheBytes(s, 2000, 1, 2));
    expect(kvCacheBytes(s, 2000, 1, 2)).toBe(2 * kvCacheBytes(s, 1000, 1, 2));
  });
  it('attentionParams matches a hand count for Mistral', () => {
    const s = parseConfig(mistral);
    expect(attentionParams(s)).toBe(4096 * 4096 + 2 * 4096 * 1024 + 4096 * 4096);
  });
});

describe('helpers', () => {
  it('parses model IDs and URLs', () => {
    expect(parseModelId('gpt2')).toBe('gpt2');
    expect(parseModelId(' Qwen/Qwen3-0.6B ')).toBe('Qwen/Qwen3-0.6B');
    expect(parseModelId('https://huggingface.co/openai/gpt-oss-20b/tree/main')).toBe('openai/gpt-oss-20b');
    expect(parseModelId('https://hfviewer.com/deepseek-ai/DeepSeek-V3')).toBe('deepseek-ai/DeepSeek-V3');
    expect(parseModelId('not a model')).toBeNull();
    expect(parseModelId('a/b/c')).toBeNull();
  });
  it('formats numbers', () => {
    expect(fmtCount(124_439_808)).toBe('124M');
    expect(fmtCount(7_241_732_096)).toBe('7.24B');
    expect(fmtCount(671e9)).toBe('671B');
    expect(fmtBytes(1.5e9)).toBe('1.50 GB');
    expect(fmtContext(131072)).toBe('128K');
    expect(fmtContext(1048576)).toBe('1M');
  });
});
