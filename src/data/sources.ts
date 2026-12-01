import type { Source } from './types';

/**
 * The 16 sources, in the order of the original list (plate numbers 1 to 16).
 * Licence fields are set only where the repository or the page states one.
 */
export const sources: Source[] = [
  {
    n: 1, slug: 'hf-viewer', name: 'HF Viewer', by: 'hfviewer.com',
    url: 'https://hfviewer.com/',
    blurb: 'Paste a Hugging Face model link and get an interactive graph of its architecture.',
    covers: 'How real transformer models are wired: layers, attention type, experts, and how model families differ.',
    topics: ['architecture', 'transformers'], embed: true,
  },
  {
    n: 2, slug: 'llm-viz', name: 'LLM Visualization', by: 'Brendan Bycroft',
    url: 'https://bbycroft.net/llm',
    blurb: 'A 3D walk through a working GPT, from token embedding to output probabilities.',
    covers: 'Every operation in one forward pass, on four model sizes: nano-gpt, GPT-2 small, GPT-2 XL and GPT-3.',
    topics: ['transformers'], embed: true,
    license: { label: 'MIT', scope: 'Code', url: 'https://github.com/bbycroft/llm-viz' }, repo: 'https://github.com/bbycroft/llm-viz',
  },
  {
    n: 3, slug: 'transformer-explainer', name: 'Transformer Explainer', by: 'Polo Club of Data Science, Georgia Tech',
    url: 'https://poloclub.github.io/transformer-explainer/',
    blurb: 'GPT-2 running live in your browser, with every stage of the model open to inspection.',
    covers: 'Tokens, embeddings, attention, the MLP and sampling, all driven by your own prompt.',
    topics: ['transformers'], embed: true,
    license: { label: 'MIT', scope: 'Code', url: 'https://github.com/poloclub/transformer-explainer' }, repo: 'https://github.com/poloclub/transformer-explainer',
  },
  {
    n: 4, slug: 'tiktokenizer', name: 'Tiktokenizer', by: 'dqbd',
    url: 'https://tiktokenizer.vercel.app/',
    blurb: 'Paste text and see how a model tokenizer splits it, with token IDs and counts.',
    covers: 'Why token counts differ from word counts, and how chat templates add special tokens.',
    topics: ['tokenization'], embed: true,
    license: { label: 'MIT', scope: 'Code', url: 'https://github.com/dqbd/tiktokenizer' }, repo: 'https://github.com/dqbd/tiktokenizer',
  },
  {
    n: 5, slug: 'embedding-projector', name: 'Embedding Projector', by: 'TensorFlow',
    url: 'https://projector.tensorflow.org/',
    blurb: 'Look at high-dimensional vectors in 2D or 3D with PCA, t-SNE and UMAP.',
    covers: 'Nearest neighbours and clusters in Word2Vec, MNIST, GNMT and Iris, or in your own vectors.',
    topics: ['embeddings'], embed: true,
  },
  {
    n: 6, slug: 'neuronpedia', name: 'Neuronpedia', by: 'Johnny Lin and contributors',
    url: 'https://www.neuronpedia.org/',
    blurb: 'An open platform for looking inside language models: features, circuits and steering.',
    covers: 'What single features in a model respond to, and how to trace or steer them.',
    topics: ['interpretability'], embed: true,
    license: { label: 'Apache-2.0', scope: 'Code', url: 'https://github.com/hijohnnylin/neuronpedia' }, repo: 'https://github.com/hijohnnylin/neuronpedia',
  },
  {
    n: 7, slug: 'mlu-explain', name: 'MLU-Explain', by: 'Amazon Machine Learning University',
    url: 'https://mlu-explain.github.io/',
    blurb: 'Visual essays on core machine learning ideas, one idea per page.',
    covers: 'From linear regression and decision trees to evaluation metrics, neural networks and double descent.',
    topics: ['classical-ml', 'neural-networks'], embed: true,
  },
  {
    n: 8, slug: 'seeing-theory', name: 'Seeing Theory', by: 'Daniel Kunin, Brown University',
    url: 'https://seeing-theory.brown.edu/',
    blurb: 'A visual introduction to probability and statistics in six chapters. The site is archived but online.',
    covers: 'Chance, conditional probability, distributions, the central limit theorem, inference and regression.',
    topics: ['math-stats'], embed: true,
    license: { label: 'Apache-2.0', scope: 'Code', url: 'https://github.com/seeingtheory/Seeing-Theory' }, repo: 'https://github.com/seeingtheory/Seeing-Theory',
  },
  {
    n: 9, slug: 'tf-playground', name: 'TensorFlow Playground', by: 'Daniel Smilkov and Shan Carter',
    url: 'https://playground.tensorflow.org/',
    blurb: 'Train a small neural network in the browser and watch it carve up the plane.',
    covers: 'How layers, activations, features and learning rate change what a network can learn.',
    topics: ['neural-networks'], embed: true,
    license: { label: 'Apache-2.0', scope: 'Code', url: 'https://github.com/tensorflow/playground' }, repo: 'https://github.com/tensorflow/playground',
  },
  {
    n: 10, slug: 'moe-guide', name: 'A Visual Guide to Mixture of Experts', by: 'Maarten Grootendorst',
    url: 'https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts',
    blurb: 'A picture-first tour of mixture-of-experts layers in large language models.',
    covers: 'Experts, routers, load balancing, the Switch Transformer, vision MoE and Mixtral 8x7B.',
    topics: ['architecture'], embed: false,
  },
  {
    n: 11, slug: 'attention-variants', name: 'Visual Guide to Attention Variants', by: 'Sebastian Raschka',
    url: 'https://magazine.sebastianraschka.com/p/visual-attention-variants',
    blurb: 'Side-by-side diagrams of the attention designs used in current open-weight LLMs.',
    covers: 'MHA, GQA, MLA, sliding-window, sparse, gated and hybrid attention, and what each saves.',
    topics: ['architecture', 'transformers'], embed: false,
  },
  {
    n: 12, slug: 'modular-handbook', name: 'LLM Inference Handbook', by: 'Modular',
    url: 'https://handbook.modular.com/llm-inference-basics/what-is-llm-inference/',
    blurb: 'A reference for running LLMs in production, with an animated view of one request.',
    covers: 'How inference works, then batching, KV cache, quantization, GPUs, kernels and operations.',
    topics: ['inference'], embed: true,
  },
  {
    n: 13, slug: 'explained-visually', name: 'Explained Visually', by: 'Victor Powell and Lewis Lehe',
    url: 'https://setosa.io/ev/',
    blurb: 'Explorable explanations of math and statistics ideas, built for play.',
    covers: 'Conditional probability, Markov chains, eigenvectors, PCA, image kernels and least squares.',
    topics: ['math-stats'], embed: true,
    license: { label: 'MIT', scope: 'Code', url: 'https://github.com/vicapow/explained-visually' }, repo: 'https://github.com/vicapow/explained-visually',
  },
  {
    n: 14, slug: 'illustrated-transformer', name: 'The Illustrated Transformer', by: 'Jay Alammar',
    url: 'https://jalammar.github.io/illustrated-transformer/',
    blurb: 'The classic picture walk through the original transformer, one tensor at a time.',
    covers: 'Encoders, decoders, self-attention, multi-head attention, positional encoding and the output layer.',
    topics: ['transformers'], embed: true,
    license: { label: 'CC BY-NC-SA 4.0', scope: 'Text and images', url: 'https://creativecommons.org/licenses/by-nc-sa/4.0/' },
  },
  {
    n: 15, slug: '3blue1brown', name: 'Neural Networks', by: '3Blue1Brown (Grant Sanderson)',
    url: 'https://www.3blue1brown.com/topics/neural-networks',
    blurb: 'The 3Blue1Brown lesson series on neural networks, backpropagation and transformers.',
    covers: 'Digit recognition, gradient descent, backpropagation, then LLMs, attention and how MLPs may store facts.',
    topics: ['neural-networks', 'transformers'], embed: true,
  },
  {
    n: 16, slug: 'zero-to-hero', name: 'Neural Networks: Zero to Hero', by: 'Andrej Karpathy',
    url: 'https://karpathy.ai/zero-to-hero.html',
    blurb: 'A code-along video course that builds from backpropagation up to a GPT and its tokenizer.',
    covers: 'Autograd, bigram and MLP language models, batch norm, WaveNet, GPT and BPE, all in Python.',
    topics: ['build-it', 'neural-networks', 'transformers', 'tokenization'], embed: true,
    license: { label: 'MIT', scope: 'Course code', url: 'https://github.com/karpathy/nn-zero-to-hero' }, repo: 'https://github.com/karpathy/nn-zero-to-hero',
  },
];

export const sourceBySlug = (slug: string) => sources.find((s) => s.slug === slug);

/** Short, factual notes shown on a source page. */
export const sourceNotes: Record<string, string> = {
  'hf-viewer': 'The example models are the ones featured on the home page. The community showcase on the site lists many more.',
  'llm-viz': 'The walkthrough moves on when you press Space. Its chapters have no separate links, so they appear under Contents.',
  'embedding-projector': 'The built-in datasets have no separate links, so they appear under Contents.',
  neuronpedia: 'The platform changes often. This list covers the main tools and the featured releases. The Explorer lists the rest.',
  'seeing-theory': 'The site is archived for reference. It stays online but no longer receives updates.',
  'moe-guide': 'The site does not allow embedding, so there is no preview here. Open the original.',
  'attention-variants': 'The site does not allow embedding, so there is no preview here. Open the original.',
  'modular-handbook': 'Every page in the handbook sitemap is listed, in chapter order. Reading times are estimates from page length.',
  'illustrated-transformer': 'The text and images of the original are CC BY-NC-SA 4.0. This atlas links to the article and does not copy it.',
  'zero-to-hero': 'The course page says more lectures are on the way. Video lengths come from the course page.',
};
