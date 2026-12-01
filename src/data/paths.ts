import type { Path } from './types';
import { resourceById } from './resources';
import { labBySlug } from './labs';

/** `r:<resource id>` points at a catalog item. `l:<slug>` points at a lab. */
export const paths: Path[] = [
  {
    slug: 'neural-networks',
    title: 'Neural networks from zero',
    pitch: 'Start here if you have never opened the box. Watch, then play, then build.',
    steps: [
      { ref: 'r:3blue1brown:neural-networks', note: 'The vocabulary: neurons, layers, weights, with digit recognition as the example.' },
      { ref: 'l:playground', note: 'Change a network yourself and see what each setting does.' },
      { ref: 'r:3blue1brown:gradient-descent', note: 'How a network improves: a cost function and a downhill walk.' },
      { ref: 'r:3blue1brown:backpropagation', note: 'The idea of backpropagation, without the calculus.' },
      { ref: 'l:backprop', note: 'Run backpropagation on a graph small enough to read.' },
      { ref: 'r:3blue1brown:backpropagation-calculus', note: 'The chain rule behind it.' },
      { ref: 'r:mlu-explain:neural-networks', note: 'A second explanation, with a computational graph, to make it stick.' },
      { ref: 'r:zero-to-hero:micrograd', note: 'Build the same engine in code.' },
    ],
  },
  {
    slug: 'how-llms-work',
    title: 'How an LLM reads and writes',
    pitch: 'Follow one prompt from text to tokens to vectors, through attention, to the next token.',
    steps: [
      { ref: 'r:3blue1brown:mini-llm', note: 'Eight minutes of plain-language overview.' },
      { ref: 'l:tokenizer', note: 'See how text turns into token IDs.' },
      { ref: 'r:tiktokenizer:tool', note: 'Check the tokenizers of real models.' },
      { ref: 'l:projector', note: 'Embeddings are vectors. Look at some.' },
      { ref: 'r:3blue1brown:gpt', note: 'Embeddings and the overall shape of a transformer.' },
      { ref: 'r:3blue1brown:attention', note: 'Attention, one step at a time.' },
      { ref: 'l:attention', note: 'Work through attention on a sentence you can edit.' },
      { ref: 'r:illustrated-transformer:article', note: 'The classic picture walk through the full model.' },
      { ref: 'r:transformer-explainer:tool', note: 'Run GPT-2 live and inspect each stage.' },
      { ref: 'r:llm-viz:walkthrough', note: 'The same forward pass in 3D, on four model sizes.' },
      { ref: 'l:sampling', note: 'How the next token is chosen from the output.' },
    ],
  },
  {
    slug: 'modern-architectures',
    title: 'Inside modern LLM architectures',
    pitch: 'What changed since the original transformer: grouped queries, latent attention, sliding windows and experts.',
    steps: [
      { ref: 'r:illustrated-transformer:article', note: 'Refresh the baseline design first.' },
      { ref: 'r:attention-variants:article', note: 'MHA, GQA, MLA, sliding window, sparse, gated and hybrid attention.' },
      { ref: 'l:model-viewer', note: 'Open a real model config and see what these choices cost in memory.' },
      { ref: 'r:moe-guide:article', note: 'Routers, experts and load balancing, in pictures.' },
      { ref: 'l:moe', note: 'Route tokens to experts and watch the load.' },
      { ref: 'r:hf-viewer:timeline', note: 'Ten years of architecture ideas on one timeline.' },
      { ref: 'r:hf-viewer:blog-architecture-trends', note: 'How fast each idea spread, measured from real weights.' },
      { ref: 'r:hf-viewer:visualizer', note: 'Open any model you care about.' },
    ],
  },
  {
    slug: 'serving-llms',
    title: 'Serving LLMs',
    pitch: 'From one request to a production service: batching, caching, quantization and memory.',
    steps: [
      { ref: 'r:modular-handbook:llm-inference-basics-what-is-llm-inference', note: 'What inference and serving mean, with an animated request.' },
      { ref: 'r:modular-handbook:llm-inference-basics-how-does-llm-inference-work', note: 'Prefill, decode and the KV cache.' },
      { ref: 'r:modular-handbook:llm-inference-basics-llm-inference-metrics', note: 'The numbers that tell you if it is fast enough.' },
      { ref: 'l:sampling', note: 'See what temperature, top-k and top-p do.' },
      { ref: 'r:modular-handbook:model-interaction-inference-parameters', note: 'The same settings, in a serving context.' },
      { ref: 'r:modular-handbook:inference-optimization-static-dynamic-continuous-batching', note: 'How requests are grouped to keep GPUs busy.' },
      { ref: 'r:modular-handbook:inference-optimization-pagedattention', note: 'Why KV-cache memory layout matters.' },
      { ref: 'l:model-viewer', note: 'Estimate the KV cache of a real model at your context length.' },
      { ref: 'r:modular-handbook:inference-optimization-prefix-caching', note: 'Reuse work across similar prompts.' },
      { ref: 'r:modular-handbook:model-preparation-llm-quantization', note: 'Trade precision for memory and speed.' },
      { ref: 'r:modular-handbook:inference-optimization-speculative-decoding', note: 'Let a small model draft for a big one.' },
      { ref: 'r:modular-handbook:getting-started-calculating-gpu-memory-for-llms', note: 'Put the numbers together for a deployment.' },
    ],
  },
  {
    slug: 'math-and-classical-ml',
    title: 'Probability, statistics and classical ML',
    pitch: 'The math and the evaluation habits that every model is judged by.',
    steps: [
      { ref: 'r:seeing-theory:basic-probability', note: 'Chance, expectation and variance.' },
      { ref: 'r:explained-visually:conditional-probability', note: 'How new information changes the odds.' },
      { ref: 'r:seeing-theory:probability-distributions', note: 'Distributions and the central limit theorem.' },
      { ref: 'l:probability', note: 'Run the law of large numbers, the CLT and Bayes yourself.' },
      { ref: 'r:seeing-theory:bayesian-inference', note: 'Priors, likelihoods and posteriors.' },
      { ref: 'r:explained-visually:ols', note: 'Where regression coefficients come from.' },
      { ref: 'r:mlu-explain:linear-regression', note: 'Linear regression as ML practitioners use it.' },
      { ref: 'r:mlu-explain:logistic-regression', note: 'From a line to a probability.' },
      { ref: 'r:mlu-explain:bias-variance', note: 'Under-fitting, over-fitting and the trade-off.' },
      { ref: 'r:mlu-explain:train-test-validation', note: 'Why we split data three ways.' },
      { ref: 'r:mlu-explain:cross-validation', note: 'A steadier estimate of test error.' },
      { ref: 'r:mlu-explain:precision-recall', note: 'Better metrics than accuracy.' },
      { ref: 'r:mlu-explain:roc-auc', note: 'Threshold-free comparison of classifiers.' },
      { ref: 'r:explained-visually:eigenvectors', note: 'The linear algebra behind PCA.' },
      { ref: 'r:explained-visually:pca', note: 'Directions of greatest variation.' },
    ],
  },
  {
    slug: 'build-it',
    title: 'Build it yourself',
    pitch: 'Karpathy’s Zero to Hero in order, with a lab beside the lectures where one helps.',
    steps: [
      { ref: 'r:zero-to-hero:micrograd', note: 'Backpropagation from scratch.' },
      { ref: 'l:backprop', note: 'Play with a graph like the one you just built.' },
      { ref: 'r:zero-to-hero:makemore-1', note: 'A bigram language model.' },
      { ref: 'r:zero-to-hero:makemore-2', note: 'An MLP language model and training basics.' },
      { ref: 'r:zero-to-hero:makemore-3', note: 'Activations, gradients and batch norm.' },
      { ref: 'r:zero-to-hero:makemore-4', note: 'Backprop by hand through the whole network.' },
      { ref: 'r:zero-to-hero:makemore-5', note: 'A WaveNet-style network.' },
      { ref: 'l:attention', note: 'See attention before you build it.' },
      { ref: 'r:zero-to-hero:gpt', note: 'A GPT from an empty file.' },
      { ref: 'l:tokenizer', note: 'Train a tiny BPE before the tokenizer lecture.' },
      { ref: 'r:zero-to-hero:tokenizer', note: 'Build the GPT tokenizer and learn why it causes odd behaviour.' },
    ],
  },
  {
    slug: 'look-inside',
    title: 'Look inside a trained model',
    pitch: 'An introduction to interpretability: features, steering, and where facts may live.',
    steps: [
      { ref: 'r:3blue1brown:mlp', note: 'How the MLP blocks of a transformer may store facts.' },
      { ref: 'r:neuronpedia:gemma-scope', note: 'The "new to interp?" entry point on Neuronpedia.' },
      { ref: 'l:features', note: 'Fetch live features from the Neuronpedia API.' },
      { ref: 'r:neuronpedia:docs-features', note: 'What a feature or latent is.' },
      { ref: 'r:neuronpedia:steer', note: 'Steer a model with a feature.' },
      { ref: 'r:neuronpedia:circuit-tracer', note: 'Trace the steps behind an answer.' },
    ],
  },
];

/** Fail the build on a broken reference. */
for (const p of paths) {
  for (const s of p.steps) {
    const [kind, ...rest] = s.ref.split(':');
    const key = rest.join(':');
    if (kind === 'r' && !resourceById.has(key)) throw new Error(`Path ${p.slug}: unknown resource ${key}`);
    if (kind === 'l' && !labBySlug(key)) throw new Error(`Path ${p.slug}: unknown lab ${key}`);
    if (kind !== 'r' && kind !== 'l') throw new Error(`Path ${p.slug}: bad ref ${s.ref}`);
  }
}

export const pathBySlug = (slug: string) => paths.find((p) => p.slug === slug);
