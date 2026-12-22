// A tanh network's weights in five groups, each of which can be drawn its own way over the draw that
// sets them all (NetworkSpec.init_groups; the engine's side is net/groups.py). Here: how the draw has
// each group, what counts as changed, and each group's numbers, real (from the engine) or sampled
// while something is dragged. Sampled values are not the engine's own; their spread is.
import type { GroupDist, GroupEntry, NetworkSpec, WeightGroup } from "../protocol";
import { DEFAULT_NET } from "../protocol";
import { chainShapes, generator, READOUT_GAIN, T_CLAMP, TANH_GAIN } from "./draws";
import type { WeightLayer } from "./view";

export type GroupNet = Pick<NetworkSpec, "widths" | "inputs" | "image_inputs" | "z_dim" | "fourier" | "fourier_dim" | "output" | "alpha" | "seed" | "init" | "init_weight" | "init_bias" | "init_nu" | "init_k" | "init_groups"> & { fourier_mode?: NetworkSpec["fourier_mode"] };
export type Parts = Record<WeightGroup, Float32Array>;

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

/** What a spread of 1 comes to in the group's own numbers, once divided: over all its matrices. */
export function unitSpread(net: GroupNet, g: WeightGroup, per: GroupEntry["per"]): number {
  const shapes = groupShapes(net, g);
  const size = shapes.reduce((n, s) => n + s.size, 0);
  return size ? Math.sqrt(shapes.reduce((sum, s) => sum + s.size / divisor(per, s) ** 2, 0) / size) : 1;
}

const near = (a: number, b: number) => Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(a), Math.abs(b));
const alike = (a: GroupEntry, b: GroupEntry) =>
  a.dist === b.dist && a.per === b.per && near(a.spread, b.spread) && (a.dist !== "student_t" || near(a.nu, b.nu)) && (a.dist !== "sparse" || a.k === b.k);

/** init_groups with a group's settings changed. Back to what the draw has: no longer changed. */
export function withGroup(net: GroupNet, g: WeightGroup, patch: Partial<GroupEntry> | null): NonNullable<NetworkSpec["init_groups"]> {
  const { [g]: _, ...rest } = net.init_groups ?? {};
  if (!patch) return rest;
  const entry = { ...groupEntry(net, g), ...patch };
  return alike(entry, groupDefault(net, g)) ? rest : { ...rest, [g]: entry };
}

export const DRAG_MOST = 60_000; // this many numbers show a histogram's shape; a wide network has millions
const STILL_MOST = 250_000;

/** The share of the numbers kept while something is dragged: one in so many. */
export const dragShare = (net: GroupNet) => 1 / Math.max(1, Math.ceil(GROUPS.reduce((n, g) => n + groupSize(net, g.value), 0) / DRAG_MOST));

/** About `share` of a group's numbers, drawn as `entry` says. */
export function sampleGroup(net: GroupNet, g: WeightGroup, share: number): Float32Array {
  const e = groupEntry(net, g);
  const shapes = groupShapes(net, g);
  const counts = shapes.map((s) => Math.ceil(s.size * share));
  const out = new Float32Array(counts.reduce((a, b) => a + b, 0));
  const r = generator(net.seed * 40503 + 29 + GROUPS.findIndex((x) => x.value === g) * 7919);
  let at = 0;
  shapes.forEach((s, i) => {
    const std = e.spread / divisor(e.per, s);
    const k = Math.min(e.k, s.cols);
    for (let n = 0; n < counts[i]; n++) {
      if (e.dist === "uniform") out[at++] = std * Math.sqrt(3) * (2 * r.uniform() - 1);
      else if (e.dist === "student_t") out[at++] = std * Math.max(-T_CLAMP, Math.min(T_CLAMP, r.normal() / Math.sqrt((2 * r.gamma(e.nu / 2)) / e.nu)));
      else if (e.dist === "sparse") out[at++] = r.uniform() * s.cols < k ? std * Math.sqrt(s.cols / k) * r.normal() : 0;
      else out[at++] = std * r.normal(); // normal, and orthogonal's entries, which spread the same
    }
  });
  return out;
}

/** Every group's numbers as the network's settings would draw them, thinned alike when there are many. */
export function sampleParts(net: GroupNet): Parts {
  const share = dragShare(net);
  return Object.fromEntries(GROUPS.map((g) => [g.value, sampleGroup(net, g.value, share)])) as Parts;
}

/** The engine's weights by group, thinned alike when there are many. */
export function splitParts(layers: WeightLayer[], zDim: number, most = STILL_MOST): Parts {
  const total = layers.reduce((n, l) => n + l.w.length + (l.b?.length ?? 0), 0);
  const step = Math.max(1, Math.ceil(total / most));
  const out: Record<WeightGroup, number[]> = { inputs: [], latent: [], hidden: [], biases: [], readout: [] };
  layers.forEach((l, i) => {
    const ins = l.cols - zDim;
    // rows and columns both taken in turn: a step that divides the row's length would read few columns
    for (let r = 0; r < l.rows; r++)
      for (let c = r % step; c < l.cols; c += step) out[i === 0 ? (c < ins ? "inputs" : "latent") : i === layers.length - 1 ? "readout" : "hidden"].push(l.w[r * l.cols + c]);
    if (l.b && i > 0 && i < layers.length - 1) for (let r = 0; r < l.b.length; r += step) out.biases.push(l.b[r]);
  });
  return Object.fromEntries(Object.entries(out).map(([g, v]) => [g, Float32Array.from(v)])) as Parts;
}

export function joinParts(parts: Parts): Float32Array {
  const all = Object.values(parts);
  const out = new Float32Array(all.reduce((n, v) => n + v.length, 0));
  let at = 0;
  for (const v of all) {
    out.set(v, at);
    at += v.length;
  }
  return out;
}

/** Where the marks stand on a group's own histogram: a uniform draw's ends, or one spread. */
export const markOf = (net: GroupNet, g: WeightGroup, e: GroupEntry) => e.spread * unitSpread(net, g, e.per) * (e.dist === "uniform" ? Math.sqrt(3) : 1);

const MOST_SPREAD = 1000;
/** The spread that puts the marks at `mark`. */
export function spreadAt(net: GroupNet, g: WeightGroup, e: GroupEntry, mark: number): number {
  const spread = mark / unitSpread(net, g, e.per) / (e.dist === "uniform" ? Math.sqrt(3) : 1);
  return Math.min(MOST_SPREAD, Number(spread.toPrecision(3)));
}

/** Half the width of a group's histogram: a power of two with room to drag the marks out several
 *  times over. The one in use stays while the marks are readable on it, so it does not jump about. */
export function axisFor(mark: number, now?: number): number {
  if (now && mark > 0.1 * now && mark < 0.5 * now) return now;
  return mark > 0 ? 2 ** Math.max(-10, Math.ceil(Math.log2(mark / 0.35) - 1e-9)) : 1;
}

/** A count that fits the list: 1,584, 65.5k, 16.8M. */
export const countShort = (n: number) => (n < 10_000 ? n.toLocaleString("en") : n < 999_950 ? `${(n / 1000).toFixed(1)}k` : `${(n / 1e6).toFixed(1)}M`);
