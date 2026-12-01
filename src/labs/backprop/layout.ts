import type { Graph, Value } from './logic';

export interface LayoutOptions {
  nodeW: number;
  nodeH: number;
  gapX: number;
  gapY: number;
  pad: number;
}

export const DEFAULT_LAYOUT: LayoutOptions = { nodeW: 120, nodeH: 60, gapX: 56, gapY: 16, pad: 16 };

export interface Placed {
  node: Value;
  col: number;
  /** Top-left corner. */
  x: number;
  y: number;
}

export interface Layout {
  placed: Map<Value, Placed>;
  cols: number;
  width: number;
  height: number;
  options: LayoutOptions;
}

/** Depth of every node: 0 for leaves and constants, otherwise 1 + the deepest child. */
export function depths(g: Graph): Map<Value, number> {
  const depth = new Map<Value, number>();
  for (const n of g.nodes) {
    let d = 0;
    for (const c of n.children) d = Math.max(d, (depth.get(c) ?? 0) + 1);
    depth.set(n, d);
  }
  return depth;
}

/**
 * Left-to-right layers. An op node sits in the column given by its depth (longest path from a leaf).
 * A leaf or constant sits just left of its first consumer, so no edge is longer than it has to be.
 * Rows inside a column are ordered by the average row of the neighbours, to reduce crossings.
 */
export function layoutGraph(g: Graph, options: LayoutOptions = DEFAULT_LAYOUT): Layout {
  const depth = depths(g);
  const parents = new Map<Value, Value[]>();
  for (const n of g.nodes) for (const c of n.children) {
    const list = parents.get(c);
    if (list) list.push(n);
    else parents.set(c, [n]);
  }
  const colOf = new Map<Value, number>();
  for (const n of g.nodes) {
    if (n.children.length === 0) {
      const ps = parents.get(n) ?? [];
      colOf.set(n, ps.length ? Math.max(0, Math.min(...ps.map((p) => depth.get(p) ?? 1)) - 1) : 0);
    } else colOf.set(n, depth.get(n) ?? 0);
  }
  const cols = Math.max(0, ...colOf.values()) + 1;
  const columns: Value[][] = Array.from({ length: cols }, () => []);
  for (const n of g.nodes) columns[colOf.get(n) ?? 0].push(n);
  const maxRows = Math.max(1, ...columns.map((c) => c.length));

  // Vertical slot of each node, as a fractional row index. Columns are centred.
  const slot = new Map<Value, number>();
  const assign = (col: Value[]) => col.forEach((n, i) => slot.set(n, i + (maxRows - col.length) / 2));
  columns.forEach(assign);

  const sweep = (c: number, neighbours: (n: Value) => Value[]) => {
    const col = columns[c];
    const keyed = col.map((n, i) => {
      const ns = neighbours(n);
      const key = ns.length ? ns.reduce((s, m) => s + (slot.get(m) ?? 0), 0) / ns.length : (slot.get(n) ?? i);
      return { n, key, i };
    });
    keyed.sort((a, b) => a.key - b.key || a.i - b.i);
    columns[c] = keyed.map((k) => k.n);
    assign(columns[c]);
  };
  for (let iter = 0; iter < 8; iter++) {
    for (let c = 1; c < cols; c++) sweep(c, (n) => n.children);
    for (let c = cols - 2; c >= 0; c--) sweep(c, (n) => parents.get(n) ?? []);
  }

  const { nodeW, nodeH, gapX, gapY, pad } = options;
  const placed = new Map<Value, Placed>();
  columns.forEach((col, c) => {
    for (const n of col) {
      placed.set(n, { node: n, col: c, x: pad + c * (nodeW + gapX), y: pad + (slot.get(n) ?? 0) * (nodeH + gapY) });
    }
  });
  return {
    placed,
    cols,
    width: pad * 2 + cols * nodeW + (cols - 1) * gapX,
    height: pad * 2 + maxRows * nodeH + (maxRows - 1) * gapY,
    options,
  };
}

/** Where an edge from `child` meets `parent`: ports are spread down the parent's left side. */
export function edgePoints(layout: Layout, parent: Value, childIndex: number): { x1: number; y1: number; x2: number; y2: number } {
  const { nodeW, nodeH } = layout.options;
  const p = layout.placed.get(parent);
  const c = layout.placed.get(parent.children[childIndex]);
  if (!p || !c) return { x1: 0, y1: 0, x2: 0, y2: 0 };
  const n = parent.children.length;
  return { x1: c.x + nodeW, y1: c.y + nodeH / 2, x2: p.x, y2: p.y + (nodeH * (childIndex + 1)) / (n + 1) };
}
