import type { Row } from './util';
import { readMinutes, res } from './util';

const H = 'https://handbook.modular.com';

/** [path, title, page word count, summary]. Word counts come from the live pages and give the reading time. */
type P = [string, string, number, string];

const chapter = (
  group: string,
  level: 1 | 2 | 3,
  topics: Row['topics'],
  pages: P[],
): Row[] =>
  pages.map(([path, title, words, summary]) => ({
    slug: path.replace(/^\/|\/$/g, '').replace(/\//g, '-'),
    title,
    url: `${H}${path}`,
    format: 'handbook' as const,
    topics,
    level,
    group,
    minutes: readMinutes(words),
    summary,
  }));

/** 12. Modular LLM Inference Handbook: every page in the sitemap, grouped by chapter. */
export const modular = res('modular-handbook', [
  { slug: 'home', title: 'LLM Inference Handbook: introduction', url: `${H}/`, format: 'handbook', topics: ['inference'], level: 1, group: 'Start',
    summary: 'The front page and map of the handbook.' },

  ...chapter('Foundations', 1, ['inference'], [
    ['/llm-inference-basics/', 'Foundations: chapter overview', 271, 'What the first chapter covers.'],
    ['/llm-inference-basics/what-is-llm-inference/', 'What is LLM inference?', 1150, 'Defines inference and serving, introduces inference servers and optimization, and includes an animated view of one request.'],
    ['/llm-inference-basics/training-inference-differences/', 'Training vs. inference', 951, 'How the two phases differ in compute, memory and goals.'],
    ['/llm-inference-basics/how-does-llm-inference-work/', 'How does an LLM work?', 3428, 'The forward pass, then the prefill and decode loop that produces tokens one at a time.'],
    ['/llm-inference-basics/cpu-vs-gpu-vs-tpu/', 'Where is LLM inference run?', 928, 'How CPUs, GPUs and TPUs compare for running LLMs.'],
    ['/llm-inference-basics/llm-inference-metrics/', 'Key metrics for LLM inference', 2260, 'The numbers used to judge an LLM service, such as time to first token and throughput.'],
  ]),

  ...chapter('Getting started', 2, ['inference'], [
    ['/getting-started/', 'Planning your deployment: chapter overview', 359, 'The choices to make before you serve a model.'],
    ['/getting-started/serverless-vs-self-hosted-llm-inference/', 'Serverless vs. self-hosted LLM inference', 1595, 'The trade-off between paying per token and running your own servers.'],
    ['/getting-started/choosing-the-right-model/', 'Choosing the right model', 2176, 'How to pick a model for your task and budget.'],
    ['/getting-started/choosing-the-right-inference-framework/', 'Choosing the right inference framework', 2846, 'How to choose between frameworks such as vLLM, SGLang, MAX and TensorRT-LLM.'],
    ['/getting-started/choosing-the-right-gpu/', 'Choosing the right GPU', 2993, 'How to pick a GPU for a given model and workload.'],
    ['/getting-started/calculating-gpu-memory-for-llms/', 'Calculating GPU memory for serving LLMs', 817, 'How to estimate the GPU memory you need to serve a model.'],
    ['/getting-started/on-prem-llms/', 'On-prem LLM deployments', 877, 'When and how to run LLMs on your own hardware.'],
    ['/getting-started/bring-your-own-cloud/', 'Bring Your Own Cloud (BYOC)', 1480, 'Running an inference service inside your own cloud account.'],
  ]),

  ...chapter('Model preparation', 2, ['inference'], [
    ['/model-preparation/', 'Model preparation: chapter overview', 189, 'What to do to a model before you serve it.'],
    ['/model-preparation/llm-quantization/', 'LLM quantization', 1883, 'Running models in lower precision, such as INT8 or FP8, to save memory and compute.'],
    ['/model-preparation/llm-fine-tuning/', 'LLM fine-tuning', 1909, 'Adapting a pretrained model to your data.'],
    ['/model-preparation/llm-distillation/', 'LLM distillation', 1040, 'Training a smaller model to copy a larger one.'],
  ]),

  ...chapter('Model interaction', 2, ['inference'], [
    ['/model-interaction/', 'Model interaction: chapter overview', 391, 'How applications talk to a served model.'],
    ['/model-interaction/inference-parameters/', 'LLM inference parameters', 2284, 'Settings such as temperature and top-p that shape the output.'],
    ['/model-interaction/prompt-engineering/', 'Prompt engineering', 2285, 'Writing prompts that give reliable output.'],
    ['/model-interaction/structured-outputs/', 'Structured outputs', 1397, 'Forcing output into a schema such as JSON.'],
    ['/model-interaction/function-calling/', 'Function calling', 515, 'How models call tools through structured requests.'],
    ['/model-interaction/model-context-protocol/', 'Model Context Protocol', 389, 'A standard way to connect models to tools and data.'],
    ['/model-interaction/agent-harnesses/', 'Agent harnesses', 1631, 'The loop and tools that wrap a model so it can act as an agent.'],
    ['/model-interaction/deterministic-inference/', 'Deterministic inference', 1950, 'Why the same prompt can give different outputs, and how to make runs repeatable.'],
    ['/model-interaction/openai-compatible-api/', 'OpenAI-compatible API', 1352, 'Serving a model behind an API shaped like OpenAI’s.'],
    ['/model-interaction/anthropic-compatible-api/', 'Anthropic-compatible API', 1157, 'Serving a model behind an API shaped like Anthropic’s.'],
  ]),

  ...chapter('Inference optimization', 2, ['inference'], [
    ['/inference-optimization/', 'Inference optimization: chapter overview', 531, 'The main ways to make serving faster and cheaper.'],
    ['/inference-optimization/static-dynamic-continuous-batching/', 'Static, dynamic and continuous batching', 1885, 'How serving systems group requests to keep GPUs busy.'],
    ['/inference-optimization/pagedattention/', 'PagedAttention', 811, 'Storing the KV cache in fixed-size blocks to cut waste.'],
    ['/inference-optimization/prefix-caching/', 'Prefix caching', 1705, 'Reusing the computed state of shared prompt prefixes.'],
    ['/inference-optimization/speculative-decoding/', 'Speculative decoding', 4246, 'A small draft model proposes tokens and the large model checks them.'],
    ['/inference-optimization/kv-cache-offloading/', 'KV cache offloading', 1930, 'Moving cached attention state off the GPU to free memory.'],
    ['/inference-optimization/prefill-decode-disaggregation/', 'Prefill-decode disaggregation', 1508, 'Running the two phases of generation on separate workers.'],
    ['/inference-optimization/data-tensor-pipeline-expert-hybrid-parallelism/', 'Data, tensor, pipeline, expert and hybrid parallelisms', 1948, 'Ways to split a model or a batch across several GPUs.'],
    ['/inference-optimization/inference-routing/', 'Inference routing', 2299, 'Sending each request to the replica or model best placed to serve it.'],
    ['/inference-optimization/offline-batch-inference/', 'Offline batch inference', 339, 'Running large jobs with no live-latency target.'],
    ['/inference-optimization/llm-performance-benchmarks/', 'LLM performance benchmarks', 1547, 'How to measure and compare serving speed.'],
  ]),

  ...chapter('Kernel optimization', 3, ['inference'], [
    ['/kernel-optimization/', 'Kernel optimization: chapter overview', 269, 'Why GPU kernels matter for LLM speed.'],
    ['/kernel-optimization/gpu-architecture-fundamentals/', 'GPU architecture', 803, 'The parts of a GPU that matter for LLM work.'],
    ['/kernel-optimization/gpu-architecture-fundamentals/threads-warps-blocks/', 'GPU threads, warps, blocks, and grids', 1837, 'How GPU work is organized and scheduled.'],
    ['/kernel-optimization/gpu-architecture-fundamentals/streaming-multiprocessors/', 'Streaming multiprocessors', 1609, 'The compute units that run GPU threads.'],
    ['/kernel-optimization/gpu-architecture-fundamentals/gpu-memory/', 'GPU memory hierarchy', 2020, 'The levels of GPU memory, and why moving data often costs more than computing on it.'],
    ['/kernel-optimization/gpu-architecture-fundamentals/tensor-cores/', 'Tensor Cores', 1164, 'The hardware units built for fast matrix math.'],
    ['/kernel-optimization/flashattention/', 'FlashAttention', 1283, 'An attention kernel that cuts memory traffic by working in tiles.'],
    ['/kernel-optimization/kernel-optimization-for-llm-inference/', 'Kernel optimization for LLM inference', 1505, 'Where custom kernels speed up LLM serving.'],
    ['/kernel-optimization/kernel-optimization-tools/', 'Choosing the right kernel optimization tool', 3061, 'How to choose a tool for writing and tuning GPU kernels.'],
  ]),

  ...chapter('Infrastructure and operations', 2, ['inference'], [
    ['/infrastructure-and-operations/', 'Infrastructure and operations: chapter overview', 432, 'Running inference as a long-lived service.'],
    ['/infrastructure-and-operations/what-is-llm-inference-infrastructure/', 'What is LLM inference infrastructure?', 2350, 'The pieces of a production serving stack.'],
    ['/infrastructure-and-operations/build-and-maintenance-cost/', 'Inference cost', 2343, 'What drives the bill, and how to estimate it.'],
    ['/infrastructure-and-operations/comprehensive-observability/', 'LLM observability', 2260, 'The metrics, logs and traces a serving system needs.'],
    ['/infrastructure-and-operations/distributed-inference/', 'Distributed inference', 1731, 'Running one model across many machines.'],
    ['/infrastructure-and-operations/fast-scaling/', 'LLM autoscaling and cold starts', 2513, 'Scaling replicas up and down, and why start-up time hurts.'],
    ['/infrastructure-and-operations/multi-cloud-and-cross-region-inference/', 'Multi-cloud and cross-region inference', 1970, 'Spreading inference across clouds and regions.'],
    ['/infrastructure-and-operations/multi-model-inference-pipelines/', 'Multi-model inference pipelines', 1939, 'Chaining several models in one request path.'],
    ['/infrastructure-and-operations/inferenceops-and-management/', 'InferenceOps and management', 680, 'Operating inference as a service over time.'],
  ]),
]);
