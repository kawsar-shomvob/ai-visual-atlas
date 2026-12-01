import type { Lab } from './types';

/**
 * Registry of in-site labs. Each lab is original code. The page lives at
 * src/pages/labs/<slug>.astro and the logic in src/labs/<slug>/.
 */
export const labs: Lab[] = [
  {
    slug: 'tokenizer',
    title: 'Tokenizer',
    tagline: 'See how text is split into tokens, using the real GPT encodings, then train your own BPE.',
    inspiredBy: ['tiktokenizer', 'zero-to-hero'],
    topics: ['tokenization'],
  },
  {
    slug: 'playground',
    title: 'Neural network playground',
    tagline: 'Train a small network in your browser and watch the decision boundary form.',
    inspiredBy: ['tf-playground', 'mlu-explain', '3blue1brown'],
    topics: ['neural-networks'],
  },
  {
    slug: 'backprop',
    title: 'Backprop by hand',
    tagline: 'Step through a tiny autograd graph: forward values, backward gradients, one descent step.',
    inspiredBy: ['zero-to-hero', '3blue1brown'],
    topics: ['neural-networks', 'build-it'],
  },
  {
    slug: 'attention',
    title: 'Attention, step by step',
    tagline: 'Queries, keys, values, scores and softmax on a sentence you can edit.',
    inspiredBy: ['illustrated-transformer', 'transformer-explainer', 'llm-viz'],
    topics: ['transformers'],
  },
  {
    slug: 'sampling',
    title: 'Next-token sampling',
    tagline: 'Temperature, top-k and top-p on a next-token distribution.',
    inspiredBy: ['transformer-explainer', 'modular-handbook'],
    topics: ['transformers', 'inference'],
  },
  {
    slug: 'moe',
    title: 'Mixture-of-experts router',
    tagline: 'Route tokens to experts, then watch load balance, capacity and dropped tokens.',
    inspiredBy: ['moe-guide'],
    topics: ['architecture'],
  },
  {
    slug: 'model-viewer',
    title: 'Model viewer',
    tagline: 'Paste a Hugging Face model ID. See its architecture, parameter count and KV-cache cost.',
    inspiredBy: ['hf-viewer', 'attention-variants', 'modular-handbook'],
    topics: ['architecture', 'inference'],
  },
  {
    slug: 'projector',
    title: 'Embedding projector',
    tagline: 'Project vectors to 2D with PCA or t-SNE. Use built-in data or paste your own.',
    inspiredBy: ['embedding-projector', 'explained-visually'],
    topics: ['embeddings', 'math-stats'],
  },
  {
    slug: 'probability',
    title: 'Probability lab',
    tagline: 'Law of large numbers, central limit theorem, Bayesian updating, least squares and Markov chains.',
    inspiredBy: ['seeing-theory', 'explained-visually', 'mlu-explain'],
    topics: ['math-stats'],
  },
  {
    slug: 'features',
    title: 'Feature lookup',
    tagline: 'Fetch live interpretability features from the Neuronpedia API.',
    inspiredBy: ['neuronpedia'],
    topics: ['interpretability'],
  },
];

export const labBySlug = (slug: string) => labs.find((l) => l.slug === slug);
