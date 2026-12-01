import type { TopicId } from './types';

export const topics: Record<TopicId, { label: string; blurb: string }> = {
  'neural-networks': { label: 'Neural networks', blurb: 'Neurons, layers, gradient descent and backpropagation.' },
  transformers: { label: 'Transformers', blurb: 'Attention, the transformer block, and how a GPT runs.' },
  tokenization: { label: 'Tokenization', blurb: 'How text becomes tokens: BPE, vocabularies, token IDs.' },
  embeddings: { label: 'Embeddings', blurb: 'Vectors for tokens, and ways to look at them.' },
  architecture: { label: 'Modern architectures', blurb: 'MoE, GQA, MLA, sliding window and hybrid models.' },
  inference: { label: 'Inference and serving', blurb: 'KV cache, batching, quantization, GPUs and operations.' },
  interpretability: { label: 'Interpretability', blurb: 'Features, circuits and steering inside trained models.' },
  'math-stats': { label: 'Math and statistics', blurb: 'Probability, inference, linear algebra and regression.' },
  'classical-ml': { label: 'Classical ML', blurb: 'Regression, trees, evaluation and bias versus variance.' },
  'build-it': { label: 'Build it yourself', blurb: 'Code-along lectures and repositories.' },
};

export const topicIds = Object.keys(topics) as TopicId[];

export const formats = {
  tool: 'Tool',
  explorable: 'Explorable',
  article: 'Article',
  video: 'Video',
  handbook: 'Handbook',
  code: 'Code',
  paper: 'Paper',
} as const;
