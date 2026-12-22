// A network's weights as the engine sends them (GET /api/layers/{id}/weights, see net/weights.py):
// a chain of matrices, each row one neuron's incoming weights. The drawer draws them as columns of
// neurons: the inputs first, then one column per layer.

/** Where weights can be put back to: the seed's draw, what a preset loaded, where training stopped. */
export type RestorePoint = "seed" | "preset" | "trained";
export type WeightLayer = { rows: number; cols: number; w: Float32Array; b: Float32Array | null };
/** Where the weights stand: as a restore point left them, changed by hand, or being trained. */
export type WeightsStatus = RestorePoint | "edited" | "training";
type RawLayer = { rows: number; cols: number; w: string; b: string | null };
export type WeightsView = {
  layers: WeightLayer[];
  inputs: string[];
  outputs: string[];
  version: number;
  /** The layer's render key when these were asked for (useWeights). */
  asked?: string;
  original: boolean;
  restore: RestorePoint[];
  status: WeightsStatus;
  /** What the change view compares with (asked for with ?ref=1): "original" is from before training. */
  ref: { name: RestorePoint | "original"; layers: WeightLayer[] } | null;
};
type Raw = { layers: RawLayer[]; inputs: string[]; outputs: string[]; version: number; original: boolean; restore?: RestorePoint[]; status?: WeightsStatus; ref?: { name: RestorePoint | "original"; layers: RawLayer[] } | null };

const floats = (b64: string) => {
  const s = atob(b64);
  const bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
};

const layers = (raw: RawLayer[]): WeightLayer[] => raw.map((l) => ({ rows: l.rows, cols: l.cols, w: floats(l.w), b: l.b === null ? null : floats(l.b) }));

export function decode(raw: Raw): WeightsView {
  return { ...raw, restore: raw.restore ?? ["seed"], status: raw.status ?? "seed", layers: layers(raw.layers), ref: raw.ref ? { name: raw.ref.name, layers: layers(raw.ref.layers) } : null };
}

export const weight = (l: WeightLayer, neuron: number, input: number) => l.w[neuron * l.cols + input];

/** Neurons in each column: the inputs, then each layer's. */
export const columnSizes = (view: WeightsView) => [view.layers[0]?.cols ?? 0, ...view.layers.map((l) => l.rows)];

export function neuronLabel(view: WeightsView, column: number, index: number): string {
  if (column === 0) return view.inputs[index] ?? `in${index + 1}`;
  if (column === view.layers.length) return view.outputs[index] ?? `out${index + 1}`;
  return `n${index + 1}`;
}

/** Every weight and bias of the chain in one array. */
export function allParams(view: { layers: WeightLayer[] }): Float32Array {
  const out = new Float32Array(view.layers.reduce((n, l) => n + l.w.length + (l.b?.length ?? 0), 0));
  let at = 0;
  for (const l of view.layers) {
    out.set(l.w, at);
    at += l.w.length;
    if (l.b) {
      out.set(l.b, at);
      at += l.b.length;
    }
  }
  return out;
}

/** The inputs column drawn condensed: the Fourier features ("cos 3", "sin 3") as one block, first. */
export type InputGroups = { names: string[]; of: number[]; members: number[][] };

/** Groups of inputs to draw as one, when there are at least `min` Fourier features; else null. */
export function inputGroups(labels: string[], min = 24): InputGroups | null {
  const isFourier = (l: string) => /^(cos|sin) \d+$/.test(l);
  const fourier = labels.flatMap((l, i) => (isFourier(l) ? [i] : []));
  if (fourier.length < min) return null;
  const rest = labels.flatMap((l, i) => (isFourier(l) ? [] : [i]));
  const members = [fourier, ...rest.map((i) => [i])];
  const of = labels.map(() => 0);
  members.forEach((m, g) => m.forEach((i) => (of[i] = g)));
  return { names: [`${fourier.length} fourier`, ...rest.map((i) => labels[i])], of, members };
}

/** The `n` inputs of a neuron with the largest weights by size, largest first. */
export function topInputs(l: WeightLayer, neuron: number, n: number): number[] {
  const row = Array.from({ length: l.cols }, (_, k) => k);
  row.sort((a, b) => Math.abs(weight(l, neuron, b)) - Math.abs(weight(l, neuron, a)));
  return row.slice(0, n);
}

/** Half the range of a neuron's bars: a whole number a little past its largest value, at least 1. */
export function barRange(values: ArrayLike<number>): number {
  let most = 0;
  for (let i = 0; i < values.length; i++) most = Math.max(most, Math.abs(values[i]));
  return Math.max(1, Math.ceil(most * 1.25));
}

/** The weights a neuron sends on: from `column`'s neuron `index` to each neuron of the next column. */
export function outgoing(view: WeightsView, column: number, index: number): number[] {
  const next = view.layers[column];
  if (!next || column < 0) return [];
  return Array.from({ length: next.rows }, (_, j) => weight(next, j, index));
}

export type Grid = { cols: number; rows: number; size: number };

/** Square cells for `n` weights in a width x height box: as large as fit, at most 18 px, row by row. */
export function cellGrid(n: number, width: number, height: number): Grid {
  for (let size = 18; size > 2; size -= 0.5) {
    const cols = Math.max(1, Math.floor(width / size));
    const rows = Math.ceil(n / cols);
    if (rows * size <= height) return { cols: Math.min(cols, n), rows, size };
  }
  const cols = Math.max(1, Math.floor(width / 2));
  return { cols: Math.min(cols, n), rows: Math.ceil(n / cols), size: 2 };
}

/** Which of the `n` cells is under the point, or null. */
export function cellAt(g: Grid, x: number, y: number, n: number): number | null {
  const c = Math.floor(x / g.size);
  const r = Math.floor(y / g.size);
  if (x < 0 || y < 0 || c >= g.cols) return null;
  const i = r * g.cols + c;
  return i < n ? i : null;
}

export type Column = { x: number; ys: number[]; step: number };

/** Columns spread across the width; each column's neurons centred, at most 14 px apart. */
export function layout(sizes: number[], width: number, height: number, pad: number): Column[] {
  const n = sizes.length;
  return sizes.map((size, c) => {
    const x = n === 1 ? width / 2 : pad + ((width - 2 * pad) * c) / (n - 1);
    const step = Math.min(14, (height - 2 * pad) / Math.max(1, size - 1));
    const top = height / 2 - (step * (size - 1)) / 2;
    return { x, ys: Array.from({ length: size }, (_, i) => top + i * step), step };
  });
}

/** The neuron under the point, if one is close. */
export function hit(cols: Column[], x: number, y: number): { column: number; index: number } | null {
  let best: { column: number; index: number } | null = null;
  let bestD = Infinity;
  cols.forEach((col, column) => {
    if (Math.abs(col.x - x) > 10 || !col.ys.length) return;
    const top = col.ys[0];
    const index = col.step > 0 ? Math.round((y - top) / col.step) : 0;
    if (index < 0 || index >= col.ys.length) return;
    const d = Math.hypot(col.x - x, col.ys[index] - y);
    if (d < Math.max(8, col.step) && d < bestD) [best, bestD] = [{ column, index }, d];
  });
  return best;
}

type Pt = readonly [number, number] | number[];

/** A link's two control points (x1, y1, x2, y2): it leaves and arrives level, like the Network tab's wires. */
export function wire(a: Pt, b: Pt): [number, number, number, number] {
  const mx = (a[0] + b[0]) / 2;
  return [mx, a[1], mx, b[1]];
}

/** The point at t (0 to 1) along a link's curve. */
export function wirePoint(a: Pt, b: Pt, t: number): [number, number] {
  const [c1x, c1y, c2x, c2y] = wire(a, b);
  const u = 1 - t;
  const k0 = u * u * u, k1 = 3 * u * u * t, k2 = 3 * u * t * t, k3 = t * t * t;
  return [k0 * a[0] + k1 * c1x + k2 * c2x + k3 * b[0], k0 * a[1] + k1 * c1y + k2 * c2y + k3 * b[1]];
}

/** Squared distance from (x, y) to a link's curve, away from its two ends. */
export function wireDist2(a: Pt, b: Pt, x: number, y: number): number {
  let best = Infinity;
  for (let s = 3; s <= 47; s++) {
    const [px, py] = wirePoint(a, b, s / 50);
    best = Math.min(best, (px - x) ** 2 + (py - y) ** 2);
  }
  return best;
}
