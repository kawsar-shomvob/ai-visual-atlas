import { describe, expect, it } from 'vitest';
import { applyEdge, backwardPlan, forwardAll, parseExpression, PRESETS, seedGrad, type Graph } from './logic';
import { DEFAULT_LAYOUT, depths, edgePoints, layoutGraph } from './layout';
import { backwardText, forwardText, num, opLabel, ruleText } from './explain';

function graph(src: string, values: Record<string, number> = {}): Graph {
  const g = parseExpression(src, values);
  forwardAll(g);
  return g;
}

describe('layout', () => {
  const L = 'e = a * b\nd = e + c\nL = d * f';
  const vals = { a: 2, b: -3, c: 10, f: -2 };

  it('depth is the longest path from a leaf', () => {
    const g = graph(L, vals);
    const d = depths(g);
    const by = (name: string) => g.nodes.find((n) => n.name === name)!;
    expect(d.get(by('a'))).toBe(0);
    expect(d.get(by('e'))).toBe(1);
    expect(d.get(by('d'))).toBe(2);
    expect(d.get(by('L'))).toBe(3);
  });

  it('every child sits in a column left of its parent', () => {
    for (const p of PRESETS) {
      const g = graph(p.source, p.values);
      const lay = layoutGraph(g);
      for (const n of g.nodes) for (const c of n.children) {
        expect(lay.placed.get(c)!.col, `${p.id}: ${c.name} -> ${n.name}`).toBeLessThan(lay.placed.get(n)!.col);
      }
    }
  });

  it('puts a leaf next to its first consumer instead of in column 0', () => {
    const g = graph(L, vals);
    const lay = layoutGraph(g);
    const col = (name: string) => lay.placed.get(g.nodes.find((n) => n.name === name)!)!.col;
    expect(col('a')).toBe(0);
    expect(col('b')).toBe(0);
    expect(col('c')).toBe(1);
    expect(col('f')).toBe(2);
    expect(col('L')).toBe(3);
  });

  it('never overlaps two boxes', () => {
    for (const p of PRESETS) {
      const g = graph(p.source, p.values);
      const lay = layoutGraph(g);
      const boxes = [...lay.placed.values()];
      const { nodeW, nodeH } = DEFAULT_LAYOUT;
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i];
          const b = boxes[j];
          const overlap = a.x < b.x + nodeW && b.x < a.x + nodeW && a.y < b.y + nodeH && b.y < a.y + nodeH;
          expect(overlap, `${p.id}: ${a.node.name} overlaps ${b.node.name}`).toBe(false);
        }
      }
      for (const b of boxes) {
        expect(b.x + nodeW).toBeLessThanOrEqual(lay.width);
        expect(b.y + nodeH).toBeLessThanOrEqual(lay.height);
      }
    }
  });

  it('gives the two inputs of a node different ports', () => {
    const g = graph('a * a', { a: 3 });
    const lay = layoutGraph(g);
    const e0 = edgePoints(lay, g.root, 0);
    const e1 = edgePoints(lay, g.root, 1);
    expect(e0.y2).not.toBe(e1.y2);
  });

  it('handles a single node', () => {
    const g = graph('a', { a: 1 });
    const lay = layoutGraph(g);
    expect(lay.cols).toBe(1);
    expect(lay.placed.size).toBe(1);
  });
});

describe('explain', () => {
  const vals = { a: 2, b: -3, c: 10, f: -2 };
  it('writes a forward line with names then numbers', () => {
    const g = graph('e = a * b\nd = e + c\nL = d * f', vals);
    const e = g.nodes.find((n) => n.name === 'e')!;
    expect(forwardText(e)).toBe('e = a × b = 2 × (−3) = −6');
    const L = g.root;
    expect(forwardText(L)).toBe('L = d × f = 4 × (−2) = −8');
  });

  it('writes unary and pow forward lines', () => {
    const g = graph('o = tanh(x)', { x: 0.5 });
    expect(forwardText(g.root)).toBe('o = tanh(x) = tanh(0.5) = 0.4621');
    const p = graph('y = x^2', { x: -3 });
    expect(forwardText(p.root)).toBe('y = x^2 = (−3)^2 = 9');
  });

  it('writes a backward line in the form grad(child) += local × grad(parent)', () => {
    const g = graph('e = a * b\nd = e + c\nL = d * f', vals);
    const plan = backwardPlan(g);
    seedGrad(g);
    const first = applyEdge(plan[0]); // L -> d
    expect(backwardText(first)).toBe('grad(d) += local × grad(L) = (−2) × 1 = −2, so grad(d) = −2');
    applyEdge(plan[1]); // L -> f
    applyEdge(plan[2]); // d -> e
    applyEdge(plan[3]); // d -> c
    const toA = applyEdge(plan[4]); // e -> a
    expect(backwardText(toA)).toBe('grad(a) += local × grad(e) = (−3) × (−2) = 6, so grad(a) = 6');
  });

  it('explains the local derivative of a product by naming the other input', () => {
    const g = graph('e = a * b\nL = e + 1', { a: 2, b: -3 });
    const e = g.nodes.find((n) => n.name === 'e')!;
    expect(ruleText(e, 0)).toContain('the other input, b = −3');
  });

  it('has a rule for every op', () => {
    const src = ['a + b', 'a - b', 'a * b', 'a / b', 'a ^ 3', '-a', 'tanh(a)', 'relu(a)', 'sigmoid(a)', 'exp(a)', 'log(a)'];
    for (const s of src) {
      const g = graph(s, { a: 2, b: 3 });
      expect(ruleText(g.root, 0).length, s).toBeGreaterThan(10);
      if (g.root.children.length === 2) expect(ruleText(g.root, 1).length, s).toBeGreaterThan(10);
    }
  });

  it('labels operations and formats numbers with a real minus sign', () => {
    const g = graph('tanh(a) * b - a ^ 2', { a: 1, b: 2 });
    const labels = g.ops.map(opLabel);
    expect(labels).toEqual(expect.arrayContaining(['tanh', '×', '−', '^2']));
    expect(num(-3)).toBe('−3');
    expect(num(0.5)).toBe('0.5');
  });
});
