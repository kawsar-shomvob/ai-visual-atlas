// Sample texts for the Tokenize view. Plain strings, no data to source.

export interface Sample {
  id: string;
  label: string;
  text: string;
}

export const DEFAULT_TEXT = [
  'Tokenizers split text into pieces called tokens.',
  'Pi is about 3.14159 and a million is 1,000,000.',
  'def area(r): return 3.14159 * r ** 2',
].join('\n');

export const SAMPLES: readonly Sample[] = [
  { id: 'english', label: 'English sentence', text: 'The quick brown fox jumps over the lazy dog. Unbelievably, tokenization is not the same as splitting on spaces.' },
  { id: 'python', label: 'Python code', text: 'def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nprint([fib(i) for i in range(10)])' },
  { id: 'numbers', label: 'Numbers', text: '3.14159 1,000,000 2026-12-02 0.000123 1234567890 -42 6.022e23' },
  { id: 'emoji', label: 'Emoji', text: 'Launch day 🚀🎉 👩‍💻 👍🏽 ❤️' },
  { id: 'bengali', label: 'Bengali', text: 'আমি বাংলায় গান গাই' },
  { id: 'chinese', label: 'Chinese', text: '我喜欢学习人工智能' },
  { id: 'url', label: 'URL', text: 'https://www.example.com/path/to/page?query=tokenizers&lang=en#section-2' },
  { id: 'spaces', label: 'Repeated spaces', text: 'one two  three   four    five        eight' },
  { id: 'special', label: '<|endoftext|>', text: '<|endoftext|>' },
];
