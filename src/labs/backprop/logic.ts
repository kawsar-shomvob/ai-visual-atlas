/**
 * Backprop by hand: a scalar autodiff engine, an expression parser and a descent step.
 * Pure TypeScript, no DOM. Reverse-mode autodiff in the style of micrograd.
 */

export type Op = 'leaf' | 'const' | '+' | '-' | '*' | '/' | 'pow' | 'neg' | 'tanh' | 'relu' | 'sigmoid' | 'exp' | 'log';

type Operand = Value | number;
const wrap = (v: Operand): Value => (typeof v === 'number' ? Value.constant(v) : v);

function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export class Value {
  data: number;
  grad = 0;
  readonly op: Op;
  /** The name the user gave this node: a variable name or a line name. Empty when unnamed. */
  label: string;
  /** Display name. Set by buildGraph: the label, the number for a constant, or a generated tN. */
  name = '';
  readonly children: Value[];
  /** Exponent for 'pow' nodes. */
  readonly exponent: number;
  trainable = false;
  /** Topological order recorded by the last call to backward(). Children come before parents. */
  topo: Value[] = [];

  constructor(data: number, op: Op, children: Value[] = [], label = '', exponent = 0) {
    this.data = data;
    this.op = op;
    this.children = children;
    this.label = label;
    this.exponent = exponent;
  }

  static leaf(data: number, label: string): Value {
    const v = new Value(data, 'leaf', [], label);
    v.name = label;
    return v;
  }
  static constant(data: number): Value {
    return new Value(data, 'const');
  }

  private make(op: Op, children: Value[], exponent = 0): Value {
    const v = new Value(0, op, children, '', exponent);
    v.data = evalOp(v);
    return v;
  }

  add(o: Operand): Value { return this.make('+', [this, wrap(o)]); }
  sub(o: Operand): Value { return this.make('-', [this, wrap(o)]); }
  mul(o: Operand): Value { return this.make('*', [this, wrap(o)]); }
  div(o: Operand): Value { return this.make('/', [this, wrap(o)]); }
  pow(k: number): Value { return this.make('pow', [this], k); }
  neg(): Value { return this.make('neg', [this]); }
  tanh(): Value { return this.make('tanh', [this]); }
  relu(): Value { return this.make('relu', [this]); }
  sigmoid(): Value { return this.make('sigmoid', [this]); }
  exp(): Value { return this.make('exp', [this]); }
  log(): Value { return this.make('log', [this]); }

  /** Reverse pass from this node: sets this.grad = 1, clears the rest, and records this.topo. */
  backward(): StepResult[] {
    const g = buildGraph(this);
    this.topo = g.nodes;
    return backwardAll(g);
  }
}

/** Value of an op node from its children's current data. Leaves and constants keep their data. */
export function evalOp(n: Value): number {
  const c = n.children;
  switch (n.op) {
    case '+': return c[0].data + c[1].data;
    case '-': return c[0].data - c[1].data;
    case '*': return c[0].data * c[1].data;
    case '/': return c[0].data / c[1].data;
    case 'pow': return Math.pow(c[0].data, n.exponent);
    case 'neg': return -c[0].data;
    case 'tanh': return Math.tanh(c[0].data);
    case 'relu': return c[0].data > 0 ? c[0].data : 0;
    case 'sigmoid': return sigmoid(c[0].data);
    case 'exp': return Math.exp(c[0].data);
    case 'log': return Math.log(c[0].data);
    default: return n.data;
  }
}

/** d(node) / d(child i), from the current values. */
export function localDerivative(n: Value, i: number): number {
  const c = n.children;
  switch (n.op) {
    case '+': return 1;
    case '-': return i === 0 ? 1 : -1;
    case '*': return i === 0 ? c[1].data : c[0].data;
    case '/': return i === 0 ? 1 / c[1].data : -c[0].data / (c[1].data * c[1].data);
    case 'pow': return n.exponent * Math.pow(c[0].data, n.exponent - 1);
    case 'neg': return -1;
    case 'tanh': return 1 - n.data * n.data;
    case 'relu': return c[0].data > 0 ? 1 : 0;
    case 'sigmoid': return n.data * (1 - n.data);
    case 'exp': return n.data;
    case 'log': return 1 / c[0].data;
    default: return 0;
  }
}

/* ----------------------------------------------------------------- graph */

export interface Graph {
  root: Value;
  /** Every node, children before parents, root last. */
  nodes: Value[];
  /** Variable leaves. From parseExpression they are in the order the text first mentions them. */
  leaves: Value[];
  /** Nodes that compute something (they have children), in topological order. */
  ops: Value[];
  /** Notes for the user, such as named lines that the last line never uses. */
  warnings: string[];
}

export function buildGraph(root: Value): Graph {
  const nodes: Value[] = [];
  const seen = new Set<Value>([root]);
  const stack: Array<{ v: Value; i: number }> = [{ v: root, i: 0 }];
  while (stack.length) {
    const top = stack[stack.length - 1];
    if (top.i < top.v.children.length) {
      const c = top.v.children[top.i++];
      if (!seen.has(c)) {
        seen.add(c);
        stack.push({ v: c, i: 0 });
      }
    } else {
      nodes.push(top.v);
      stack.pop();
    }
  }
  const used = new Set(nodes.map((n) => n.label).filter(Boolean));
  let k = 0;
  for (const n of nodes) {
    if (n.label) n.name = n.label;
    else if (n.op === 'const') n.name = fmt(n.data);
    else {
      do k++;
      while (used.has(`t${k}`));
      n.name = `t${k}`;
    }
  }
  return {
    root,
    nodes,
    leaves: nodes.filter((n) => n.op === 'leaf'),
    ops: nodes.filter((n) => n.children.length > 0),
    warnings: [],
  };
}

/** Recompute every op node from the leaves. */
export function forwardAll(g: Graph): void {
  for (const n of g.nodes) if (n.children.length) n.data = evalOp(n);
}

/** Zero every gradient. */
export function clearGrads(g: Graph): void {
  for (const n of g.nodes) n.grad = 0;
}

/** Start a backward pass: zero every gradient and set the root's gradient to 1. */
export function seedGrad(g: Graph): void {
  clearGrads(g);
  g.root.grad = 1;
}

export interface EdgeStep {
  parent: Value;
  childIndex: number;
}

export interface StepResult {
  parent: Value;
  child: Value;
  childIndex: number;
  /** d(parent) / d(child). */
  local: number;
  parentGrad: number;
  /** local x parentGrad: the amount added to the child's gradient. */
  delta: number;
  childGradAfter: number;
}

/** Every (parent, child) edge in reverse topological order of the parents. */
export function backwardPlan(g: Graph): EdgeStep[] {
  const plan: EdgeStep[] = [];
  for (let i = g.nodes.length - 1; i >= 0; i--) {
    const parent = g.nodes[i];
    for (let c = 0; c < parent.children.length; c++) plan.push({ parent, childIndex: c });
  }
  return plan;
}

/** grad(child) += local derivative x grad(parent). */
export function applyEdge(step: EdgeStep): StepResult {
  const { parent, childIndex } = step;
  const child = parent.children[childIndex];
  const local = localDerivative(parent, childIndex);
  const parentGrad = parent.grad;
  const delta = local * parentGrad;
  child.grad += delta;
  return { parent, child, childIndex, local, parentGrad, delta, childGradAfter: child.grad };
}

/** Full reverse pass. Returns every update in order. */
export function backwardAll(g: Graph): StepResult[] {
  seedGrad(g);
  return backwardPlan(g).map(applyEdge);
}

export interface DescentResult {
  before: number;
  after: number;
  lr: number;
  updates: Array<{ leaf: Value; from: number; to: number; grad: number }>;
}

/** One gradient descent step on the root: data -= lr x grad for every trainable leaf. */
export function descentStep(g: Graph, lr: number): DescentResult {
  forwardAll(g);
  const before = g.root.data;
  backwardAll(g);
  const updates: DescentResult['updates'] = [];
  for (const leaf of g.leaves) {
    if (!leaf.trainable) continue;
    const from = leaf.data;
    leaf.data = from - lr * leaf.grad;
    updates.push({ leaf, from, to: leaf.data, grad: leaf.grad });
  }
  forwardAll(g);
  return { before, after: g.root.data, lr, updates };
}

/* ---------------------------------------------------------------- format */

/** Short, stable number text: up to 4 decimals, exponent form for very small or large values. */
export function fmt(x: number): string {
  if (Number.isNaN(x)) return 'NaN';
  if (!Number.isFinite(x)) return x > 0 ? '∞' : '-∞';
  if (x === 0) return '0';
  const ax = Math.abs(x);
  if (ax >= 1e6 || ax < 1e-4) return x.toExponential(2);
  const s = Number(x.toFixed(4)).toString();
  return s === '-0' ? '0' : s;
}

/* ---------------------------------------------------------------- parser */

export class ParseError extends Error {
  /** 0-based character index in the source. */
  readonly pos: number;
  constructor(message: string, pos: number) {
    super(message);
    this.name = 'ParseError';
    this.pos = pos;
  }
}

/** 1-based line and column of a character index. */
export function locate(src: string, pos: number): { line: number; col: number } {
  const before = src.slice(0, Math.max(0, pos));
  const line = before.split('\n').length;
  const col = pos - (before.lastIndexOf('\n') + 1) + 1;
  return { line, col };
}

type TokKind = 'num' | 'id' | 'op' | 'lp' | 'rp' | 'comma' | 'eq' | 'sep' | 'eof';
interface Tok {
  kind: TokKind;
  text: string;
  pos: number;
  value: number;
}

const FUNCTIONS = ['tanh', 'relu', 'sigmoid', 'exp', 'log', 'pow'];
const MAX_NODES = 500;
const MAX_TOKENS = 3000;
const MAX_DEPTH = 60;
/** Values for variables that the caller did not give, in order of first appearance. */
const DEFAULT_VALUES = [2, -3, 10, -2, 4, 0.5, -1, 3];

const NUM_RE = /(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/y;
const ID_RE = /[A-Za-z_][A-Za-z0-9_]*/y;

function tokenize(src: string): Tok[] {
  const toks: Tok[] = [];
  let i = 0;
  const push = (kind: TokKind, text: string, pos: number, value = 0) => {
    if (toks.length >= MAX_TOKENS) throw new ParseError('This input is too long.', pos);
    toks.push({ kind, text, pos, value });
  };
  while (i < src.length) {
    const ch = src[i];
    if (ch === ' ' || ch === '\t' || ch === '\r') {
      i++;
    } else if (ch === '\n' || ch === ';') {
      if (toks.length && toks[toks.length - 1].kind !== 'sep') push('sep', ch, i);
      i++;
    } else if ((ch >= '0' && ch <= '9') || (ch === '.' && src[i + 1] >= '0' && src[i + 1] <= '9')) {
      NUM_RE.lastIndex = i;
      const m = NUM_RE.exec(src);
      if (!m) throw new ParseError(`Unexpected character "${ch}".`, i);
      push('num', m[0], i, Number(m[0]));
      i += m[0].length;
    } else if (/[A-Za-z_]/.test(ch)) {
      ID_RE.lastIndex = i;
      const m = ID_RE.exec(src);
      if (!m) throw new ParseError(`Unexpected character "${ch}".`, i);
      push('id', m[0], i);
      i += m[0].length;
    } else if (ch === '*' && src[i + 1] === '*') {
      push('op', '^', i);
      i += 2;
    } else if (ch === '+' || ch === '-' || ch === '*' || ch === '/' || ch === '^') {
      push('op', ch, i);
      i++;
    } else if (ch === '(') {
      push('lp', ch, i);
      i++;
    } else if (ch === ')') {
      push('rp', ch, i);
      i++;
    } else if (ch === ',') {
      push('comma', ch, i);
      i++;
    } else if (ch === '=') {
      push('eq', ch, i);
      i++;
    } else {
      throw new ParseError(`Unexpected character "${ch}".`, i);
    }
  }
  while (toks.length && toks[toks.length - 1].kind === 'sep') toks.pop();
  push('eof', '', src.length);
  return toks;
}

class Parser {
  private i = 0;
  private depth = 0;
  private count = 0;
  /** Variables and named lines, by name. */
  readonly env = new Map<string, Value>();
  readonly assigned = new Map<string, Value>();
  private newVars = 0;
  /** Names that were created as free variables, in order. */
  readonly variableNames: string[] = [];

  constructor(private readonly toks: Tok[], private readonly values: Record<string, number>) {}

  private get tok(): Tok { return this.toks[this.i]; }
  /** Kind of the current token. A method, so TypeScript does not narrow it across calls. */
  private kind(): TokKind { return this.toks[this.i].kind; }
  private next(): Tok { return this.toks[this.i++]; }

  private node(v: Value): Value {
    if (++this.count > MAX_NODES) throw new ParseError(`This expression has more than ${MAX_NODES} nodes. Shorten it.`, this.tok.pos);
    return v;
  }

  /** Build an op node. If every child is a constant, fold it into a constant. */
  private op(op: Op, children: Value[], exponent = 0): Value {
    const v = new Value(0, op, children, '', exponent);
    v.data = evalOp(v);
    if (children.every((c) => c.op === 'const')) return this.node(Value.constant(v.data));
    return this.node(v);
  }

  parseProgram(): Value {
    if (this.toks.every((t) => t.kind === 'sep' || t.kind === 'eof')) {
      throw new ParseError('Type an expression, for example (a*b + c) * f.', 0);
    }
    let last: Value | null = null;
    for (;;) {
      while (this.kind() === 'sep') this.next();
      if (this.kind() === 'eof') break;
      last = this.statement();
      const k = this.kind();
      if (k === 'sep') continue;
      if (k === 'eof') break;
      this.leftover();
    }
    if (!last) throw new ParseError('Type an expression, for example (a*b + c) * f.', 0);
    return last;
  }

  private leftover(): never {
    const t = this.tok;
    if (t.kind === 'rp') throw new ParseError('Unexpected ")". There is no matching "(".', t.pos);
    if (t.kind === 'eq') throw new ParseError('Unexpected "=". Use one name on the left, as in y = a * b.', t.pos);
    if (t.kind === 'comma') throw new ParseError('Unexpected ",". Commas only separate function arguments.', t.pos);
    throw new ParseError(`Unexpected "${t.text}". Put an operator such as * between two values.`, t.pos);
  }

  private statement(): Value {
    const t = this.tok;
    const nxt = this.toks[this.i + 1];
    if (t.kind === 'id' && nxt.kind === 'eq') {
      if (FUNCTIONS.includes(t.text)) throw new ParseError(`"${t.text}" is a function name. Pick another name.`, t.pos);
      if (this.env.has(t.text)) throw new ParseError(`"${t.text}" is already used. Pick a new name.`, t.pos);
      this.i += 2;
      const v = this.expr();
      // A node that already has a name (a variable or an earlier line) keeps it: the new name is an alias.
      if (v.op !== 'leaf' && !v.label) v.label = t.text;
      this.env.set(t.text, v);
      this.assigned.set(t.text, v);
      return v;
    }
    return this.expr();
  }

  private expr(): Value {
    let left = this.term();
    while (this.tok.kind === 'op' && (this.tok.text === '+' || this.tok.text === '-')) {
      const op = this.next().text as '+' | '-';
      const right = this.term();
      left = this.op(op, [left, right]);
    }
    return left;
  }

  private term(): Value {
    let left = this.unary();
    while (this.tok.kind === 'op' && (this.tok.text === '*' || this.tok.text === '/')) {
      const op = this.next().text as '*' | '/';
      const right = this.unary();
      left = this.op(op, [left, right]);
    }
    return left;
  }

  private unary(): Value {
    const t = this.tok;
    if (t.kind === 'op' && (t.text === '-' || t.text === '+')) {
      this.next();
      if (++this.depth > MAX_DEPTH) throw new ParseError('Too many nested operators.', t.pos);
      const operand = this.unary();
      this.depth--;
      return t.text === '-' ? this.op('neg', [operand]) : operand;
    }
    return this.power();
  }

  private power(): Value {
    const base = this.atom();
    if (this.tok.kind === 'op' && this.tok.text === '^') {
      const caret = this.next();
      const exp = this.unary();
      if (exp.op !== 'const') throw new ParseError('The exponent must be a number, for example x^2.', caret.pos);
      return this.op('pow', [base], exp.data);
    }
    return base;
  }

  private atom(): Value {
    const t = this.tok;
    if (t.kind === 'num') {
      this.next();
      return this.node(Value.constant(t.value));
    }
    if (t.kind === 'lp') {
      this.next();
      if (++this.depth > MAX_DEPTH) throw new ParseError('Too many nested parentheses.', t.pos);
      const v = this.expr();
      if (this.tok.kind !== 'rp') throw new ParseError('Missing closing parenthesis.', this.tok.pos);
      this.next();
      this.depth--;
      return v;
    }
    if (t.kind === 'id') {
      this.next();
      if (this.tok.kind === 'lp') return this.call(t);
      const known = this.env.get(t.text);
      if (known) return known;
      const value = Object.prototype.hasOwnProperty.call(this.values, t.text) && Number.isFinite(this.values[t.text])
        ? this.values[t.text]
        : DEFAULT_VALUES[this.newVars % DEFAULT_VALUES.length];
      this.newVars++;
      const leaf = this.node(Value.leaf(value, t.text));
      this.env.set(t.text, leaf);
      this.variableNames.push(t.text);
      return leaf;
    }
    const prev = this.i > 0 ? this.toks[this.i - 1] : null;
    const after = prev && prev.kind !== 'sep' ? ` after "${prev.text}"` : '';
    if (t.kind === 'eof') throw new ParseError(`Expected a number, variable or function${after || ' at the end of the input'}.`, t.pos);
    throw new ParseError(`Expected a number, variable or function${after}, found "${t.text}".`, t.pos);
  }

  private call(nameTok: Tok): Value {
    if (!FUNCTIONS.includes(nameTok.text)) {
      throw new ParseError(`Unknown function "${nameTok.text}". Use tanh, relu, sigmoid, exp, log or pow.`, nameTok.pos);
    }
    this.next(); // (
    if (++this.depth > MAX_DEPTH) throw new ParseError('Too many nested parentheses.', nameTok.pos);
    const args: Value[] = [this.expr()];
    while (this.tok.kind === 'comma') {
      this.next();
      args.push(this.expr());
    }
    if (this.tok.kind !== 'rp') throw new ParseError('Missing closing parenthesis.', this.tok.pos);
    this.next();
    this.depth--;
    const name = nameTok.text;
    if (name === 'pow') {
      if (args.length !== 2) throw new ParseError('pow needs two arguments, as in pow(x, 2).', nameTok.pos);
      if (args[1].op !== 'const') throw new ParseError('The exponent must be a number, for example pow(x, 2).', nameTok.pos);
      return this.op('pow', [args[0]], args[1].data);
    }
    if (args.length !== 1) throw new ParseError(`${name} needs one argument, as in ${name}(x).`, nameTok.pos);
    return this.op(name as Op, [args[0]]);
  }
}

/**
 * Turn text into a graph. One expression, or several lines separated by new lines or semicolons.
 * A line such as `e = a * b` names a node. The last line is the root. Variables become leaves;
 * the same name always gives the same leaf. `values` sets leaf values by name.
 */
export function parseExpression(src: string, values: Record<string, number> = {}): Graph {
  const parser = new Parser(tokenize(src), values);
  const root = parser.parseProgram();
  const g = buildGraph(root);
  // Leaves in the order the text first mentions them, not the order a walk from the output finds them.
  const mention = new Map(parser.variableNames.map((n, i) => [n, i] as const));
  g.leaves.sort((a, b) => (mention.get(a.label) ?? 0) - (mention.get(b.label) ?? 0));
  const inGraph = new Set(g.nodes);
  for (const [name, node] of parser.assigned) {
    if (!inGraph.has(node)) g.warnings.push(`"${name}" is not used by the last line, so it is not drawn.`);
  }
  return g;
}

/* --------------------------------------------------------------- presets */

export interface Preset {
  id: string;
  label: string;
  /** One sentence about what the preset shows. */
  note: string;
  source: string;
  values: Record<string, number>;
  trainable: string[];
  learningRate: number;
}

export const PRESETS: readonly Preset[] = [
  {
    id: 'l',
    label: 'L = (a·b + c)·f',
    note: 'The classic five-leaf example. Each leaf changes L through a different path.',
    source: 'e = a * b\nd = e + c\nL = d * f',
    values: { a: 2, b: -3, c: 10, f: -2 },
    trainable: ['a', 'b', 'c', 'f'],
    learningRate: 0.02,
  },
  {
    id: 'neuron',
    label: 'One tanh neuron',
    note: 'Two inputs, two weights and a bias. The bias is chosen so the output is about 0.7071.',
    source: 'o = tanh(x1*w1 + x2*w2 + b)',
    values: { x1: 2, x2: 0, w1: -3, w2: 1, b: 6.8813735870195432 },
    trainable: ['w1', 'w2', 'b'],
    learningRate: 0.1,
  },
  {
    id: 'network',
    label: '2-2-1 network, one data point',
    note: 'Two inputs, two tanh hidden neurons, one tanh output and a squared-error loss against one target.',
    source: 'h1 = tanh(w1*x1 + w2*x2 + b1)\nh2 = tanh(w3*x1 + w4*x2 + b2)\no = tanh(w5*h1 + w6*h2 + b3)\nloss = (o - t)^2',
    values: { x1: 1, x2: -1, t: 0.5, w1: 0.6, w2: -0.4, b1: 0.1, w3: -0.5, w4: 0.8, b2: -0.2, w5: 0.7, w6: -0.9, b3: 0.3 },
    trainable: ['w1', 'w2', 'b1', 'w3', 'w4', 'b2', 'w5', 'w6', 'b3'],
    learningRate: 0.3,
  },
];
