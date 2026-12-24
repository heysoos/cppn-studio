// The weights drawer's views that follow training and edits: the change since a restore point, the
// gradient's push on each weight, and each band's share of the gradient over time (GET
// /api/layers/{id}/grads). A band is one matrix of the chain: the weights from one column to the next.
import { decodeTrace, type RawTrace, type Trace } from "./trace";
import { decode, type InputGroups, type RestorePoint, type WeightLayer, type WeightsView } from "./view";

/** a - b, weight by weight and bias by bias. */
export function difference(a: WeightLayer[], b: WeightLayer[]): WeightLayer[] {
  return a.map((l, i) => {
    const o = b[i];
    const w = new Float32Array(l.w.length);
    for (let k = 0; k < w.length; k++) w[k] = l.w[k] - (o?.w[k] ?? 0);
    const bias = l.b && Float32Array.from(l.b, (v, k) => v - (o?.b?.[k] ?? 0));
    return { rows: l.rows, cols: l.cols, w, b: bias };
  });
}

/** The size below which a share `p` of the values' sizes fall. */
export function percentile(values: ArrayLike<number>, p: number): number {
  if (!values.length) return 0;
  const sizes = Float32Array.from(values, Math.abs).sort();
  return sizes[Math.min(sizes.length - 1, Math.floor((sizes.length - 1) * p))];
}

export function bandNames(bands: number): string[] {
  const col = (c: number) => (c === 0 ? "Inputs" : c === bands ? "Out" : `L${c}`);
  return Array.from({ length: bands }, (_, i) => `${col(i)} → ${col(i + 1)}`);
}

/** Each band's own scale: the size below which a share `p` of its values fall (never zero). */
export function bandScales(layers: WeightLayer[], p: number): number[] {
  return layers.map((l) => Math.max(1e-12, percentile(l.w, p)));
}

/** A band's inputs condensed by group: one column per group, the member with the largest size
 *  standing for it; `member(i, g)` says which input that is for neuron i. */
export function condense(l: WeightLayer, groups: InputGroups): { layer: WeightLayer; member: (i: number, g: number) => number } {
  const G = groups.names.length;
  const w = new Float32Array(l.rows * G);
  const pick = new Int32Array(l.rows * G);
  for (let i = 0; i < l.rows; i++)
    groups.members.forEach((m, g) => {
      let best = m[0];
      for (const j of m) if (Math.abs(l.w[i * l.cols + j]) > Math.abs(l.w[i * l.cols + best])) best = j;
      w[i * G + g] = l.w[i * l.cols + best];
      pick[i * G + g] = best;
    });
  return { layer: { rows: l.rows, cols: G, w, b: l.b }, member: (i, g) => pick[i * G + g] };
}

/** The band whose stacked share holds `v`, or null. */
export function bandAt(stacked: [number, number][], v: number): number | null {
  const k = stacked.findIndex(([lo, hi]) => v >= lo && v < hi);
  return k < 0 ? null : k;
}

/** Each step's shares, smoothed (an exponential average, `keep` of the last each step). */
export function smoothShares(rows: number[][], keep = 0.95): number[][] {
  let last: number[] | null = null;
  return rows.map((row) => (last = last ? row.map((v, i) => keep * last![i] + (1 - keep) * v) : row.slice()));
}

/** Shares stacked from the bottom: each band's [below, above]. */
export function stack(shares: number[]): [number, number][] {
  let below = 0;
  return shares.map((v) => [below, (below += v)] as [number, number]);
}

/** The bands into and out of a column of neurons (0: the inputs, `bands`: the outputs). */
export function bandsOfColumn(column: number, bands: number): number[] {
  return [column - 1, column].filter((b) => b >= 0 && b < bands);
}

const energy = (l: WeightLayer) => l.w.reduce((s, v) => s + v * v, 0) || 1;

/** For each band a neuron touches, its part of that band's gradient energy (0 to 1), keyed by band. */
export function neuronShare(push: WeightLayer[], column: number, index: number): Record<number, number> {
  const out: Record<number, number> = {};
  const into = push[column - 1];
  if (into) {
    let s = 0;
    for (let k = 0; k < into.cols; k++) s += into.w[index * into.cols + k] ** 2;
    out[column - 1] = s / energy(into);
  }
  const from = push[column];
  if (from) {
    let s = 0;
    for (let j = 0; j < from.rows; j++) s += from.w[j * from.cols + index] ** 2;
    out[column] = s / energy(from);
  }
  return out;
}

/** One weight's part of its band's gradient energy. */
export function linkShare(push: WeightLayer[], band: number, neuron: number, input: number): number {
  const l = push[band];
  return l ? l.w[neuron * l.cols + input] ** 2 / energy(l) : 0;
}

/** A gain dragged `dy` px (down is positive): 1 at rest, 80 px up adds 1, and on down through zero. */
export const gainAt = (dy: number) => +(1 - dy / 80).toFixed(3);

export type Grads = { layers: WeightLayer[]; shares: number[][]; clipped: number; of: number; step: number; trace: Trace | null };
type RawGrads = { layers: { rows: number; cols: number; w: string; b: string | null }[]; shares: number[][]; clipped: number; of: number; step: number; trace?: RawTrace };

export function decodeGrads(raw: RawGrads): Grads {
  const view = decode({ layers: raw.layers, inputs: [], outputs: [], version: 0, original: false });
  return { ...raw, layers: view.layers, trace: decodeTrace(raw.trace) };
}

/** The gradients, if they are of a network of this shape. The last ones read stay after training ends,
 *  and the network can be reshaped since. */
export function gradsFor(grads: Grads | null, layers: WeightLayer[]): Grads | null {
  if (!grads || grads.layers.length !== layers.length) return null;
  return grads.layers.every((l, i) => l.rows === layers[i].rows && l.cols === layers[i].cols) ? grads : null;
}

/** Whether a neuron, or with no `i` a whole column, is in a network with these column sizes. */
export const hasNeuron = (sizes: number[], n: { col: number; i?: number }) => n.col < sizes.length && (n.i === undefined || n.i < sizes[n.col]);
export const hasLink = (sizes: number[], k: { l: number; i: number; j: number }) => hasNeuron(sizes, { col: k.l, i: k.j }) && hasNeuron(sizes, { col: k.l + 1, i: k.i });

/** What the change view compares with, named for the drawer. */
export function refLabel(name: string | undefined): string {
  if (name === "original") return "since training started";
  return name ? `since the ${name as RestorePoint} weights` : "";
}

/** Label heights moved apart to at least `gap`, each crowd centred where its labels wanted to be,
 * all within [lo, hi]; returned in the order given. */
export function spreadLabels(ys: number[], gap: number, lo: number, hi: number): number[] {
  const order = ys.map((_, i) => i).sort((a, b) => ys[a] - ys[b]);
  type Crowd = { ids: number[]; want: number; top: number };
  const crowds: Crowd[] = [];
  const place = (c: Crowd) => {
    const span = (c.ids.length - 1) * gap;
    c.top = Math.min(Math.max(c.want - span / 2, lo), Math.max(lo, hi - span));
  };
  for (const i of order) {
    let c: Crowd = { ids: [i], want: ys[i], top: 0 };
    place(c);
    while (crowds.length) {
      const prev = crowds[crowds.length - 1];
      if (prev.top + prev.ids.length * gap <= c.top + 1e-9) break;
      crowds.pop();
      const ids = prev.ids.concat(c.ids);
      c = { ids, want: ids.reduce((s, k) => s + ys[k], 0) / ids.length, top: 0 };
      place(c);
    }
    crowds.push(c);
  }
  const out = ys.slice();
  for (const c of crowds) c.ids.forEach((id, k) => (out[id] = c.top + k * gap));
  return out;
}

/** How much to fade links so their ink (the sum of alpha × width × length) covers about `cover` of
 * the area they are drawn in: 1 when they are sparse, never below `floor`. */
export function inkScale(ink: number, area: number, cover = 0.4, floor = 0.06): number {
  if (ink <= 0) return 1;
  return Math.max(floor, Math.min(1, (cover * area) / ink));
}

export type { WeightsView };
