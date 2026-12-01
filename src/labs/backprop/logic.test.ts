import { describe, expect, it } from 'vitest';
import {
  ParseError,
  PRESETS,
  Value,
  applyEdge,
  backwardAll,
  backwardPlan,
  buildGraph,
  descentStep,
  fmt,
  forwardAll,
  parseExpression,
  seedGrad,
} from './logic';

/** Small seeded PRNG so the random-expression test is reproducible. */
function rng32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function build(src: string, values: Record<string, number> = {}) {
  const g = parseExpression(src, values);
  forwardAll(g);
  return g;
}
function grads(src: string, values: Record<string, number>): Record<string, number> {
  const g = build(src, values);
  backwardAll(g);
  return Object.fromEntries(g.leaves.map((l) => [l.label, l.grad]));
}
function leaf(g: ReturnType<typeof parseExpression>, name: string): Value {
  const v = g.leaves.find((l) => l.label === name);
  if (!v) throw new Error(`no leaf ${name}`);
  return v;
}

describe('Value API (micrograd style)', () => {
  it('L = (a*b + c) * f gives L = -8 and the known gradients', () => {
    const a = Value.leaf(2, 'a');
    const b = Value.leaf(-3, 'b');
    const c = Value.leaf(10, 'c');
    const f = Value.leaf(-2, 'f');
    const L = a.mul(b).add(c).mul(f);
    expect(L.data).toBe(-8);
    L.backward();
    expect(L.grad).toBe(1);
    expect(a.grad).toBe(6);
    expect(b.grad).toBe(-4);
    expect(c.grad).toBe(-2);
    expect(f.grad).toBe(4);
  });

  it('records a topological order with children before parents and the root last', () => {
    const a = Value.leaf(2, 'a');
    const b = Value.leaf(3, 'b');
    const e = a.mul(b);
    const L = e.add(a);
    L.backward();
    expect(L.topo[L.topo.length - 1]).toBe(L);
    for (const n of L.topo) for (const c of n.children) expect(L.topo.indexOf(c)).toBeLessThan(L.topo.indexOf(n));
    expect(new Set(L.topo).size).toBe(L.topo.length);
    expect(L.topo.length).toBe(4);
  });

  it('computes every op forward', () => {
    const x = Value.leaf(0.5, 'x');
    const y = Value.leaf(-2, 'y');
    expect(x.add(y).data).toBe(-1.5);
    expect(x.sub(y).data).toBe(2.5);
    expect(x.mul(y).data).toBe(-1);
    expect(x.div(y).data).toBe(-0.25);
    expect(y.pow(3).data).toBe(-8);
    expect(y.neg().data).toBe(2);
    expect(x.tanh().data).toBeCloseTo(Math.tanh(0.5), 14);
    expect(y.relu().data).toBe(0);
    expect(x.relu().data).toBe(0.5);
    expect(x.sigmoid().data).toBeCloseTo(1 / (1 + Math.exp(-0.5)), 14);
    expect(x.exp().data).toBeCloseTo(Math.exp(0.5), 14);
    expect(x.log().data).toBeCloseTo(Math.log(0.5), 14);
  });
});

describe('single-neuron example', () => {
  const values = { x1: 2, x2: 0, w1: -3, w2: 1, b: 6.8813735870195432 };
  it('o = tanh(x1*w1 + x2*w2 + b) is about 0.7071 with the known gradients', () => {
    const g = build('o = tanh(x1*w1 + x2*w2 + b)', values);
    backwardAll(g);
    expect(g.root.data).toBeCloseTo(0.7071, 4);
    expect(leaf(g, 'x1').grad).toBeCloseTo(-1.5, 4);
    expect(leaf(g, 'w1').grad).toBeCloseTo(1.0, 4);
    expect(leaf(g, 'x2').grad).toBeCloseTo(0.5, 4);
    expect(leaf(g, 'w2').grad).toBeCloseTo(0.0, 4);
    expect(leaf(g, 'b').grad).toBeCloseTo(0.5, 4);
  });
  it('the same expression without a name gives the same numbers', () => {
    const g = build('tanh(w1*x1 + w2*x2 + b)', values);
    backwardAll(g);
    expect(g.root.data).toBeCloseTo(0.7071, 4);
    expect(leaf(g, 'w1').grad).toBeCloseTo(1.0, 4);
  });
});

describe('gradients through every op', () => {
  it('+, -, *, /', () => {
    expect(grads('a + b', { a: 1, b: 2 })).toEqual({ a: 1, b: 1 });
    expect(grads('a - b', { a: 1, b: 2 })).toEqual({ a: 1, b: -1 });
    expect(grads('a * b', { a: 3, b: -4 })).toEqual({ a: -4, b: 3 });
    const d = grads('a / b', { a: 3, b: 2 });
    expect(d.a).toBeCloseTo(0.5, 12);
    expect(d.b).toBeCloseTo(-0.75, 12);
  });
  it('pow and neg', () => {
    expect(grads('a^3', { a: 2 }).a).toBeCloseTo(12, 12);
    expect(grads('a**2', { a: -3 }).a).toBeCloseTo(-6, 12);
    expect(grads('a^-1', { a: 2 }).a).toBeCloseTo(-0.25, 12);
    expect(grads('-a', { a: 5 }).a).toBe(-1);
    expect(grads('pow(a, 4)', { a: 2 }).a).toBeCloseTo(32, 12);
  });
  it('tanh, sigmoid, exp, log, relu', () => {
    expect(grads('tanh(a)', { a: 0.3 }).a).toBeCloseTo(1 - Math.tanh(0.3) ** 2, 12);
    const s = 1 / (1 + Math.exp(-0.7));
    expect(grads('sigmoid(a)', { a: 0.7 }).a).toBeCloseTo(s * (1 - s), 12);
    expect(grads('exp(a)', { a: 0.7 }).a).toBeCloseTo(Math.exp(0.7), 12);
    expect(grads('log(a)', { a: 4 }).a).toBeCloseTo(0.25, 12);
    expect(grads('relu(a)', { a: 2 }).a).toBe(1);
    expect(grads('relu(a)', { a: -2 }).a).toBe(0);
  });
  it('gradients add where a node is used twice', () => {
    // d/da (a*a + a) = 2a + 1
    expect(grads('a*a + a', { a: 3 }).a).toBe(7);
    // L = (a + a) * a  ->  dL/da = 2a + (a + a) = 4a
    expect(grads('(a + a) * a', { a: 3 }).a).toBe(12);
  });
  it('lists leaves in the order the text first mentions them', () => {
    const g = build('h = a * b\nz = c + h', { a: 1, b: 2, c: 3 });
    expect(g.leaves.map((l) => l.label)).toEqual(['a', 'b', 'c']);
    const net = parseExpression(PRESETS.find((p) => p.id === 'network')!.source, {});
    expect(net.leaves.map((l) => l.label)).toEqual(['w1', 'x1', 'w2', 'x2', 'b1', 'w3', 'w4', 'b2', 'w5', 'w6', 'b3', 't']);
  });
  it('a variable name always maps to one leaf node', () => {
    const g = build('a*b + a*c', { a: 2, b: 3, c: 4 });
    expect(g.leaves.map((l) => l.label)).toEqual(['a', 'b', 'c']);
    expect(g.leaves.length).toBe(3);
  });
});

describe('parser', () => {
  const val = (src: string, v: Record<string, number> = {}) => build(src, v).root.data;

  it('follows operator precedence and associativity', () => {
    expect(val('2 + 3 * 4')).toBe(14);
    expect(val('(2 + 3) * 4')).toBe(20);
    expect(val('10 - 4 - 3')).toBe(3);
    expect(val('100 / 10 / 5')).toBe(2);
    expect(val('2 ^ 3 ^ 2')).toBe(512);
    expect(val('-2 ^ 2')).toBe(-4);
    expect(val('2 * -3')).toBe(-6);
    expect(val('--4')).toBe(4);
    expect(val('+4')).toBe(4);
    expect(val('2 ** 10')).toBe(1024);
  });
  it('reads decimals and exponent notation', () => {
    expect(val('.5 + 1.25')).toBeCloseTo(1.75, 12);
    expect(val('1e-3 * 2')).toBeCloseTo(0.002, 12);
    expect(val('2.5E2')).toBe(250);
  });
  it('handles the brief examples', () => {
    expect(val('(a*b + c) * f', { a: 2, b: -3, c: 10, f: -2 })).toBe(-8);
    expect(val('tanh(w1*x1 + w2*x2 + b)', { w1: -3, x1: 2, w2: 1, x2: 0, b: 6.8813735870195432 })).toBeCloseTo(0.7071, 4);
  });
  it('supports named lines that label intermediate nodes', () => {
    const g = build('e = a * b\nd = e + c\nL = d * f', { a: 2, b: -3, c: 10, f: -2 });
    expect(g.root.label).toBe('L');
    expect(g.root.data).toBe(-8);
    expect(g.nodes.map((n) => n.label)).toEqual(expect.arrayContaining(['e', 'd', 'L']));
    expect(g.leaves.map((l) => l.label)).toEqual(['a', 'b', 'c', 'f']);
    backwardAll(g);
    expect(leaf(g, 'a').grad).toBe(6);
  });
  it('accepts semicolons between statements', () => {
    const g = build('h = a * 2; h + a', { a: 5 });
    expect(g.root.data).toBe(15);
  });
  it('uses given values for variables and defaults the rest', () => {
    const g = parseExpression('a + b', { a: 7 });
    expect(leaf(g, 'a').data).toBe(7);
    expect(Number.isFinite(leaf(g, 'b').data)).toBe(true);
  });
  it('gives a clear error with a position', () => {
    const bad = (src: string) => {
      try {
        parseExpression(src, {});
      } catch (e) {
        expect(e).toBeInstanceOf(ParseError);
        return e as ParseError;
      }
      throw new Error(`expected a parse error for "${src}"`);
    };
    expect(bad('(a*b').message).toMatch(/closing parenthesis/i);
    expect(bad('a*b)').message).toMatch(/unexpected "\)"/i);
    expect(bad('a +').message).toMatch(/expected a (number|value)/i);
    expect(bad('a @ b').message).toMatch(/unexpected character "@"/i);
    expect(bad('a @ b').pos).toBe(2);
    expect(bad('2 x').message).toMatch(/operator/i);
    expect(bad('foo(a)').message).toMatch(/unknown function "foo"/i);
    expect(bad('tanh(a, b)').message).toMatch(/one argument/i);
    expect(bad('a ^ b').message).toMatch(/exponent must be a number/i);
    expect(bad('').message).toMatch(/type an expression/i);
    expect(bad('   \n  ').message).toMatch(/type an expression/i);
    expect(bad('tanh(').message).toMatch(/expected/i);
    expect(bad('()').message).toMatch(/expected/i);
    expect(bad('1..2').message).toBeTruthy();
  });
  it('rejects expressions that are far too large', () => {
    const huge = Array.from({ length: 600 }, () => 'a').join(' + ');
    expect(() => parseExpression(huge, {})).toThrow(ParseError);
    expect(() => parseExpression('('.repeat(500) + 'a' + ')'.repeat(500), {})).toThrow(ParseError);
  });
  it('lists named lines that the last line never uses', () => {
    const g = parseExpression('z = a * 2\nb + 1', {});
    expect(g.warnings.join(' ')).toMatch(/z/);
  });
});

describe('numerical differentiation on random expressions', () => {
  const vars = ['a', 'b', 'c'];
  function randomExpr(r: () => number, depth: number): string {
    if (depth === 0 || r() < 0.2) {
      return r() < 0.85 ? vars[Math.floor(r() * vars.length)] : (0.5 + r() * 2).toFixed(2);
    }
    const a = randomExpr(r, depth - 1);
    const b = randomExpr(r, depth - 1);
    switch (Math.floor(r() * 10)) {
      case 0:
        return `(${a} + ${b})`;
      case 1:
        return `(${a} - ${b})`;
      case 2:
        return `(${a} * ${b})`;
      case 3:
        return `(${a} / (1 + (${b})^2))`;
      case 4:
        return `tanh(${a})`;
      case 5:
        return `sigmoid(${a})`;
      case 6:
        return `exp(tanh(${a}))`;
      case 7:
        return `log(1 + (${a})^2)`;
      case 8:
        return `relu(${a} + ${b})`;
      default:
        return `(${a})^3`;
    }
  }

  it('matches central differences for 60 seeded random expressions', () => {
    const r = rng32(2024);
    let checked = 0;
    for (let t = 0; t < 60; t++) {
      const src = randomExpr(r, 4);
      const values = { a: r() * 2 - 1, b: r() * 2 - 1, c: r() * 2 - 1 };
      const g = build(src, values);
      if (g.leaves.length === 0) continue; // a constant expression has nothing to differentiate
      backwardAll(g);
      for (const l of g.leaves) {
        const f = (x: number) => build(src, { ...values, [l.label]: x }).root.data;
        const eps = 1e-6;
        const numeric = (f(values[l.label as 'a' | 'b' | 'c'] + eps) - f(values[l.label as 'a' | 'b' | 'c'] - eps)) / (2 * eps);
        const rel = Math.abs(l.grad - numeric) / Math.max(Math.abs(l.grad) + Math.abs(numeric), 1e-4);
        expect(rel, `${src} d/d${l.label}: analytic ${l.grad} numeric ${numeric}`).toBeLessThan(1e-5);
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(60);
  });
});

describe('step by step', () => {
  it('the plan visits parents in reverse topological order and matches the full backward pass', () => {
    const g = build('e = a * b\nd = e + c\nL = d * f', { a: 2, b: -3, c: 10, f: -2 });
    const plan = backwardPlan(g);
    // L has 2 children, d has 2, e has 2.
    expect(plan.length).toBe(6);
    const parentOrder = plan.map((s) => s.parent.label);
    expect(parentOrder).toEqual(['L', 'L', 'd', 'd', 'e', 'e']);
    seedGrad(g);
    expect(g.root.grad).toBe(1);
    const results = plan.map((s) => applyEdge(s));
    expect(results[0].parent.label).toBe('L');
    expect(results[0].local).toBe(-2); // dL/dd = f
    expect(results[0].delta).toBe(-2);
    expect(leaf(g, 'a').grad).toBe(6);
    expect(leaf(g, 'b').grad).toBe(-4);
    expect(leaf(g, 'c').grad).toBe(-2);
    expect(leaf(g, 'f').grad).toBe(4);
  });
  it('seedGrad clears old gradients', () => {
    const g = build('a*b', { a: 2, b: 3 });
    backwardAll(g);
    seedGrad(g);
    expect(leaf(g, 'a').grad).toBe(0);
    expect(g.root.grad).toBe(1);
  });
  it('a duplicated child gets one update per use', () => {
    const g = build('a*a', { a: 3 });
    const plan = backwardPlan(g);
    expect(plan.length).toBe(2);
    seedGrad(g);
    plan.forEach((s) => applyEdge(s));
    expect(leaf(g, 'a').grad).toBe(6);
  });
  it('forwardAll recomputes values after a leaf changes', () => {
    const g = build('a*b + c', { a: 2, b: 3, c: 1 });
    expect(g.root.data).toBe(7);
    leaf(g, 'a').data = 5;
    forwardAll(g);
    expect(g.root.data).toBe(16);
  });
  it('buildGraph orders nodes children first and names the unnamed ones', () => {
    const g = build('(a*b + c) * f', { a: 2, b: -3, c: 10, f: -2 });
    const names = g.nodes.map((n) => n.name);
    expect(new Set(names).size).toBe(names.length);
    expect(g.ops.length).toBe(3);
    expect(g.ops.every((n) => n.name.length > 0)).toBe(true);
  });
});

describe('descent step', () => {
  it('moves trainable leaves against the gradient and reports loss before and after', () => {
    const g = build('(w*x - t)^2', { w: 0.5, x: 2, t: 3 });
    leaf(g, 'w').trainable = true;
    const r = descentStep(g, 0.05);
    // loss = (1 - 3)^2 = 4, dLoss/dw = 2 (w x - t) x = -8, new w = 0.5 + 0.4
    expect(r.before).toBeCloseTo(4, 12);
    expect(leaf(g, 'w').data).toBeCloseTo(0.9, 12);
    expect(r.after).toBeCloseTo((0.9 * 2 - 3) ** 2, 12);
    expect(r.after).toBeLessThan(r.before);
    expect(r.updates).toHaveLength(1);
    expect(r.updates[0].from).toBe(0.5);
    // x and t are not trainable and do not move
    expect(leaf(g, 'x').data).toBe(2);
    expect(leaf(g, 't').data).toBe(3);
  });
  it('does nothing when no leaf is trainable', () => {
    const g = build('a*b', { a: 1, b: 2 });
    const r = descentStep(g, 0.1);
    expect(r.updates).toHaveLength(0);
    expect(r.after).toBe(r.before);
  });
});

describe('presets', () => {
  for (const p of PRESETS) {
    it(`"${p.label}" parses and builds`, () => {
      const g = parseExpression(p.source, p.values);
      forwardAll(g);
      expect(Number.isFinite(g.root.data)).toBe(true);
      for (const name of p.trainable) expect(g.leaves.some((l) => l.label === name)).toBe(true);
      expect(g.warnings).toEqual([]);
    });
  }
  it('the 2-2-1 network fits its data point with descent steps', () => {
    const p = PRESETS.find((x) => x.id === 'network');
    if (!p) throw new Error('network preset missing');
    const g = parseExpression(p.source, p.values);
    for (const l of g.leaves) l.trainable = p.trainable.includes(l.label);
    forwardAll(g);
    const start = g.root.data;
    for (let i = 0; i < 40; i++) descentStep(g, p.learningRate);
    expect(g.root.data).toBeLessThan(start * 0.1);
  });
  it('the L preset reproduces the known numbers', () => {
    const p = PRESETS.find((x) => x.id === 'l');
    if (!p) throw new Error('L preset missing');
    const g = parseExpression(p.source, p.values);
    backwardAll(g);
    expect(g.root.data).toBe(-8);
    expect(leaf(g, 'a').grad).toBe(6);
  });
});

describe('fmt', () => {
  it('prints short, stable numbers', () => {
    expect(fmt(-8)).toBe('-8');
    expect(fmt(0.70710678)).toBe('0.7071');
    expect(fmt(6.8813735870195432)).toBe('6.8814');
    expect(fmt(0)).toBe('0');
    expect(fmt(-0)).toBe('0');
    expect(fmt(0.00001234)).toBe('1.23e-5');
    expect(fmt(1234567)).toBe('1.23e+6');
    expect(fmt(Number.NaN)).toBe('NaN');
    expect(fmt(Infinity)).toBe('∞');
    expect(fmt(-Infinity)).toBe('-∞');
  });
  it('buildGraph accepts any Value as a root', () => {
    const a = Value.leaf(2, 'a');
    const g = buildGraph(a.mul(a));
    expect(g.leaves).toHaveLength(1);
    expect(g.nodes).toHaveLength(2);
  });
});
