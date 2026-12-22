// A tanh network's weights in five groups, each of which can be drawn its own way over the draw that
// sets them all (NetworkSpec.init_groups; the engine's side is net/groups.py). Here: how the draw has
// each group, what counts as changed, and each group's numbers, real (from the engine) or sampled
// while something is dragged. Sampled values are not the engine's own; their spread is.
import type { GroupChanges, GroupDist, GroupEntry, NetworkSpec, WeightGroup } from "../protocol";
import { DEFAULT_NET } from "../protocol";
import { chainShapes, generator, READOUT_GAIN, T_CLAMP, TANH_GAIN } from "./draws";
import type { WeightLayer } from "./view";

export type GroupNet = Pick<NetworkSpec, "widths" | "inputs" | "image_inputs" | "z_dim" | "fourier" | "fourier_dim" | "output" | "alpha" | "seed" | "init" | "init_weight" | "init_bias" | "init_nu" | "init_k" | "init_groups"> & { fourier_mode?: NetworkSpec["fourier_mode"] };
export type Groups = NonNullable<NetworkSpec["init_groups"]>;
/** A group's numbers, one kept in every `step`. */
export type Part = { v: Float32Array; step: number };
export type Parts = Record<WeightGroup, Part>;

export const GROUPS: readonly { value: WeightGroup; label: string; help: string }[] = [
  { value: "inputs", label: "Inputs", help: "Weights from the coordinates and images into the first layer. They set how busy the picture is." },
  { value: "latent", label: "Latent", help: "Weights from the latent values into the first layer. They shift its patterns." },
  { value: "hidden", label: "Hidden", help: "Weights between the hidden layers. Wider: harder edges." },
  { value: "biases", label: "Biases", help: "The hidden neurons' offsets. Wider moves shapes away from the centre." },
  { value: "readout", label: "Readout", help: "Weights into the output. Wider: stronger colours." },
];
/** Sparse and Orthogonal need a matrix, so the biases do not have them. */
export const distAllowed = (g: WeightGroup, d: GroupDist) => g !== "biases" || (d !== "sparse" && d !== "orthogonal");

const UNIFORM_SD = 1 / Math.sqrt(3); // the spread of a uniform draw in ±1
const WAVES_GAIN = 2.5;

/** How the draw makes this group. */
export function groupDefault(net: GroupNet, g: WeightGroup): GroupEntry {
  const init = net.init ?? "classic";
  const base = { nu: net.init_nu ?? DEFAULT_NET.init_nu, k: net.init_k ?? DEFAULT_NET.init_k };
  if (init === "classic") {
    if (g === "hidden" || g === "readout") return { dist: "normal", spread: 1, per: "none", ...base };
    if (g !== "inputs") return { dist: "uniform", spread: UNIFORM_SD, per: "in", ...base };
    const gain = (net.fourier_mode ?? "classic") === "classic" ? 1 : WAVES_GAIN * Math.SQRT2;
    return net.fourier ? { dist: "uniform", spread: UNIFORM_SD * gain, per: "in", ...base } : { dist: "uniform", spread: UNIFORM_SD, per: "none", ...base };
  }
  if (init === "xavier" || init === "kaiming") return { dist: "normal", spread: g === "biases" ? 0 : g === "readout" ? 1 : TANH_GAIN, per: init === "xavier" ? "avg" : "in", ...base };
  if (g === "biases") return { dist: "normal", spread: net.init_bias ?? DEFAULT_NET.init_bias, per: "none", ...base };
  return { dist: init, spread: (net.init_weight ?? DEFAULT_NET.init_weight) * (g === "readout" ? READOUT_GAIN : 1), per: "in", ...base };
}

export const groupEntry = (net: GroupNet, g: WeightGroup): GroupEntry => net.init_groups?.[g] ?? groupDefault(net, g);

/** Each matrix of the group: its numbers and columns, and its neurons' inputs and outputs. */
export function groupShapes(net: GroupNet, g: WeightGroup): { size: number; cols: number; fanIn: number; fanOut: number }[] {
  const shapes = chainShapes(net);
  const first = shapes[0];
  if (g === "inputs" || g === "latent") {
    const cols = g === "latent" ? net.z_dim : first.cols - net.z_dim;
    // classic draws the two apart; the other draws treat them as one matrix
    return [{ size: first.rows * cols, cols, fanIn: (net.init ?? "classic") === "classic" ? cols : first.cols, fanOut: first.rows }];
  }
  const layers = g === "readout" ? shapes.slice(-1) : shapes.slice(1, -1);
  return layers.map(({ rows, cols }) => ({ size: g === "biases" ? rows : rows * cols, cols, fanIn: cols, fanOut: rows }));
}

export const groupSize = (net: GroupNet, g: WeightGroup) => groupShapes(net, g).reduce((n, s) => n + s.size, 0);

/** The groups this network has: with one layer there is nothing hidden between, and no biases. */
export const groupsIn = (net: GroupNet): WeightGroup[] => GROUPS.map((g) => g.value).filter((g) => groupSize(net, g) > 0);
export const groupsChanged = (net: GroupNet): WeightGroup[] => groupsIn(net).filter((g) => net.init_groups?.[g]);

const divisor = (per: GroupEntry["per"], s: { fanIn: number; fanOut: number }) => Math.sqrt(per === "none" ? 1 : per === "in" ? s.fanIn : (s.fanIn + s.fanOut) / 2);

/** Where a spread of 1 puts the marks on the group's own histogram, over all its matrices: one spread
 *  out, or a uniform draw's ends. Sparse: the spread of the weights that are not zero. */
export function unitMark(net: GroupNet, g: WeightGroup, e: GroupEntry): number {
  let sum = 0;
  let drawn = 0;
  for (const s of groupShapes(net, g)) {
    sum += s.size / divisor(e.per, s) ** 2;
    drawn += e.dist === "sparse" ? (s.size * Math.min(e.k, s.cols)) / s.cols : s.size;
  }
  return drawn ? Math.sqrt(sum / drawn) * (e.dist === "uniform" ? Math.sqrt(3) : 1) : 1;
}

const near = (a: number, b: number) => Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(a), Math.abs(b));
const alike = (a: GroupEntry, b: GroupEntry) =>
  a.dist === b.dist && a.per === b.per && near(a.spread, b.spread) && (a.dist !== "student_t" || near(a.nu, b.nu)) && (a.dist !== "sparse" || a.k === b.k);

/** init_groups with these changes, as the engine makes them (net/groups.py fill_groups): each group
 *  named takes the settings given and keeps its others; null puts it, or all of them, back to the draw.
 *  A group that ends up as the draw has it is not a changed one. */
export function withChanges(net: GroupNet, changes: GroupChanges | null): Groups {
  if (!changes) return {};
  const out: Groups = {};
  for (const { value: g } of GROUPS) {
    const change = changes[g];
    if (change === undefined) {
      if (net.init_groups?.[g]) out[g] = net.init_groups[g];
    } else if (change) {
      const entry = { ...groupEntry(net, g), ...change };
      if (!alike(entry, groupDefault(net, g))) out[g] = entry;
    }
  }
  return out;
}

/** Up to this many of a group's numbers show its histogram's shape; a wide layer has millions. */
export const DRAG_MOST = 1 << 14;
const STILL_MOST = 1 << 16;
/** One in how many of `size` numbers is kept, a power of two: every one of a small group's. */
export const stepFor = (size: number, most: number) => 2 ** Math.max(0, Math.ceil(Math.log2(size / most)));
/** The number kept from the n-th run of `step`: a different place in each, so no column of a matrix is missed. */
const keptAt = (n: number, step: number) => n * step + ((n * 37) % step);

function thin(v: Float32Array, step: number): Float32Array {
  if (step <= 1) return v;
  const out: number[] = [];
  for (let n = 0; keptAt(n, step) < v.length; n++) out.push(v[keptAt(n, step)]);
  return Float32Array.from(out);
}

/** One in `step` of a group's numbers, drawn as `entry` says. */
export function samplePart(net: GroupNet, g: WeightGroup): Part {
  const e = groupEntry(net, g);
  const shapes = groupShapes(net, g);
  const step = stepFor(groupSize(net, g), DRAG_MOST);
  const counts = shapes.map((s) => Math.ceil(s.size / step));
  const v = new Float32Array(counts.reduce((a, b) => a + b, 0));
  const r = generator(net.seed * 40503 + 29 + GROUPS.findIndex((x) => x.value === g) * 7919);
  let at = 0;
  shapes.forEach((s, i) => {
    const std = e.spread / divisor(e.per, s);
    const k = Math.min(e.k, s.cols);
    for (let n = 0; n < counts[i]; n++) {
      if (e.dist === "uniform") v[at++] = std * Math.sqrt(3) * (2 * r.uniform() - 1);
      else if (e.dist === "student_t") v[at++] = std * Math.max(-T_CLAMP, Math.min(T_CLAMP, r.normal() / Math.sqrt((2 * r.gamma(e.nu / 2)) / e.nu)));
      else if (e.dist === "sparse") v[at++] = r.uniform() * s.cols < k ? std * Math.sqrt(s.cols / k) * r.normal() : 0;
      else v[at++] = std * r.normal(); // normal, and orthogonal's entries, which spread the same
    }
  });
  return { v, step };
}

/** Every group's numbers as the network's settings would draw them. */
export const sampleParts = (net: GroupNet): Parts => Object.fromEntries(GROUPS.map((g) => [g.value, samplePart(net, g.value)])) as Parts;

/** The engine's weights by group. */
export function splitParts(layers: WeightLayer[], zDim: number, most = STILL_MOST): Parts {
  // each group as runs of columns [from, to) of its matrices, or a layer's biases
  type Run = { of: Float32Array; rows: number; cols: number; from: number; to: number };
  const runs: Record<WeightGroup, Run[]> = { inputs: [], latent: [], hidden: [], biases: [], readout: [] };
  layers.forEach((l, i) => {
    const run = (from: number, to: number): Run => ({ of: l.w, rows: l.rows, cols: l.cols, from, to });
    if (i === 0) {
      const ins = Math.max(0, l.cols - zDim);
      runs.inputs.push(run(0, ins));
      runs.latent.push(run(ins, l.cols));
    } else if (i === layers.length - 1) runs.readout.push(run(0, l.cols));
    else runs.hidden.push(run(0, l.cols));
    if (l.b && i > 0 && i < layers.length - 1) runs.biases.push({ of: l.b, rows: l.b.length, cols: 1, from: 0, to: 1 });
  });
  const part = (of: Run[]): Part => {
    const step = stepFor(of.reduce((n, r) => n + r.rows * (r.to - r.from), 0), most);
    const v: number[] = [];
    for (const r of of) {
      const width = r.to - r.from;
      for (let n = 0; keptAt(n, step) < r.rows * width; n++) {
        const at = keptAt(n, step);
        v.push(r.of[Math.floor(at / width) * r.cols + r.from + (at % width)]);
      }
    }
    return { v: Float32Array.from(v), step };
  };
  return Object.fromEntries(Object.entries(runs).map(([g, r]) => [g, part(r)])) as Parts;
}

/** The whole network's numbers, and one group's among them: every group thinned as much as the
 *  largest, so each counts for its share. */
export function joinParts(parts: Parts, g: WeightGroup): { all: Float32Array; part: Float32Array } {
  const step = Math.max(...Object.values(parts).map((p) => p.step));
  const each = Object.fromEntries(Object.entries(parts).map(([k, p]) => [k, thin(p.v, step / p.step)])) as Record<WeightGroup, Float32Array>;
  const all = new Float32Array(Object.values(each).reduce((n, v) => n + v.length, 0));
  let at = 0;
  for (const v of Object.values(each)) {
    all.set(v, at);
    at += v.length;
  }
  return { all, part: each[g] };
}

/** Where the marks stand on a group's own histogram. */
export const markOf = (net: GroupNet, g: WeightGroup, e: GroupEntry) => e.spread * unitMark(net, g, e);

const MOST_SPREAD = 1000;
/** The spread that puts the marks at `mark`. */
export const spreadAt = (net: GroupNet, g: WeightGroup, e: GroupEntry, mark: number) => Math.min(MOST_SPREAD, Number((mark / unitMark(net, g, e)).toPrecision(3)));

/** Half the width of a group's histogram: a power of two with room to drag the marks out several
 *  times over. The one in use stays while the marks are readable on it, so it does not jump about. */
export function axisFor(mark: number, now?: number): number {
  if (now && mark > 0.1 * now && mark < 0.5 * now) return now;
  return mark > 0 ? 2 ** Math.max(-10, Math.ceil(Math.log2(mark / 0.35) - 1e-9)) : 1;
}

/** A count that fits the list: 1,584, 65.5k, 16.8M. */
export const countShort = (n: number) => (n < 10_000 ? n.toLocaleString("en") : n < 999_950 ? `${(n / 1000).toFixed(1)}k` : `${(n / 1e6).toFixed(1)}M`);
