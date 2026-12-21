// What a draw of starting weights looks like as numbers, for the weights histogram while the pad is
// dragged: the same spreads as the engine's draws (net/cppn.py _init, _init_scheme, _init_standard),
// from a small seeded generator here, so the histogram follows the pad without asking the engine.
// The values are not the engine's own; their spread is.
import type { InitScheme, NetworkSpec } from "../protocol";

type Net = Pick<NetworkSpec, "widths" | "inputs" | "image_inputs" | "z_dim" | "fourier" | "fourier_dim" | "output" | "alpha" | "seed">;
export type Draw = { init?: InitScheme; init_weight?: number; init_bias?: number; init_nu?: number; init_k?: number };

const OUTPUTS = { rgb: 3, hsv: 3, oklab: 3, mono: 1 } as const;
const CHANNELS: Record<string, number> = { grey: 1, rgb: 3, rgba: 4 };
const TANH_GAIN = 5 / 3;
const READOUT_GAIN = 2;
const T_CLAMP = 8;

/** Each matrix of the chain (net/weights.py): the inputs and latent side by side, the hidden layers, the readout. */
export function chainShapes(net: Net): { rows: number; cols: number }[] {
  const inputs = net.fourier ? 2 * net.fourier_dim : net.inputs.length + net.image_inputs.reduce((n, i) => n + (CHANNELS[i.channels ?? "grey"] ?? 1), 0);
  const widths = net.widths.length ? net.widths : [1];
  return [
    { rows: widths[0], cols: inputs + net.z_dim },
    ...widths.slice(1).map((rows, i) => ({ rows, cols: widths[i] })),
    { rows: OUTPUTS[net.output] + (net.alpha ? 1 : 0), cols: widths[widths.length - 1] },
  ];
}

/** How many numbers the network learns, weights and biases, as the weights drawer shows them (the
 *  engine's chain): tanh networks have no bias into the first layer or the readout; sine and
 *  filter networks have one on every layer and read the inputs themselves, not Fourier features. */
export function paramTotal(net: Net & { activation?: string }): number {
  const tanh = net.activation !== "sine" && net.activation !== "mfn";
  const shapes = chainShapes(tanh ? net : { ...net, fourier: false });
  return shapes.reduce((n, s, i) => n + s.rows * s.cols + (!tanh || (i > 0 && i < shapes.length - 1) ? s.rows : 0), 0);
}

/** A count of weights and biases, short: "11.1k params". */
export const paramShort = (n: number) => `${n >= 1000 ? `${(n / 1000).toFixed(1)}k` : n} params`;

/** mulberry32: small, fast, seeded. */
function generator(seed: number) {
  let a = seed >>> 0 || 1;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  // Marsaglia and Tsang, for the Student-t's chi-squared
  const gamma = (k: number): number => {
    if (k < 1) return gamma(k + 1) * uniform() ** (1 / k);
    const d = k - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = normal();
      const v = (1 + c * x) ** 3;
      if (v > 0 && Math.log(1 - uniform()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
    }
  };
  return { uniform, normal, gamma };
}

/** Every weight (no biases) of a tanh network drawn `draw`'s way. */
export function sampleWeights(net: Net, draw: Draw): Float32Array {
  const shapes = chainShapes(net);
  const out = new Float32Array(shapes.reduce((n, s) => n + s.rows * s.cols, 0));
  const g = generator(net.seed * 2654435761 + 17);
  const scheme = draw.init ?? "classic";
  const sw = draw.init_weight ?? 2;
  const nu = draw.init_nu ?? 3;
  let at = 0;
  shapes.forEach(({ rows, cols }, i) => {
    const last = i === shapes.length - 1;
    for (let r = 0; r < rows; r++) {
      const keep = new Set<number>();
      if (scheme === "sparse") {
        const k = Math.min(Math.max(1, draw.init_k ?? 4), cols);
        while (keep.size < k) keep.add(Math.floor(g.uniform() * cols));
      }
      for (let c = 0; c < cols; c++) {
        let v: number;
        if (scheme === "classic") {
          // the first layer uniform in ±1 (the latent ±1/√z), the rest normal with spread 1
          v = i === 0 ? (2 * g.uniform() - 1) * (c >= cols - net.z_dim ? 1 / Math.sqrt(Math.max(1, net.z_dim)) : 1) : g.normal();
        } else if (scheme === "xavier" || scheme === "kaiming") {
          const gain = last ? 1 : TANH_GAIN;
          v = g.normal() * gain * (scheme === "xavier" ? Math.sqrt(2 / (rows + cols)) : 1 / Math.sqrt(cols));
        } else {
          const std = sw / Math.sqrt(cols);
          if (scheme === "student_t") v = Math.max(-T_CLAMP, Math.min(T_CLAMP, g.normal() / Math.sqrt((2 * g.gamma(nu / 2)) / nu))) * std;
          else if (scheme === "sparse") v = keep.has(c) ? g.normal() * std * Math.sqrt(cols / keep.size) : 0;
          else v = g.normal() * std; // normal, and orthogonal's entries, which spread the same
          if (last) v *= READOUT_GAIN;
        }
        out[at++] = v;
      }
    }
  });
  return out;
}

/** A tanh network's weights and biases as `sampleWeights` and the engine draw them, each layer's
 *  weights then its biases (hidden layers only): what the drawn network's histogram holds. */
export function sampleParams(net: Net, draw: Draw): Float32Array {
  const w = sampleWeights(net, draw);
  const shapes = chainShapes(net);
  const out = new Float32Array(paramTotal(net));
  const g = generator(net.seed * 40503 + 29);
  const scheme = draw.init ?? "classic";
  let from = 0;
  let at = 0;
  shapes.forEach(({ rows, cols }, i) => {
    out.set(w.subarray(from, from + rows * cols), at);
    from += rows * cols;
    at += rows * cols;
    if (i === 0 || i === shapes.length - 1) return;
    for (let r = 0; r < rows; r++) {
      out[at++] =
        scheme === "classic" ? (2 * g.uniform() - 1) / Math.sqrt(cols) : scheme === "xavier" || scheme === "kaiming" ? 0 : g.normal() * (draw.init_bias ?? 0.5);
    }
  });
  return out;
}

/** The root mean square: how far the weights spread. */
export function spread(values: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < values.length; i++) s += values[i] * values[i];
  return Math.sqrt(s / Math.max(1, values.length));
}

/** How far each side of zero a histogram of `values` reaches: the 99th percentile by size, a little past, at least 0.5. */
export function histRange(values: ArrayLike<number>): number {
  const n = values.length;
  const sizes = new Float32Array(n);
  for (let i = 0; i < n; i++) sizes[i] = Math.abs(values[i]);
  const p99 = n ? kth(sizes, Math.min(n - 1, Math.floor(n * 0.99))) : 0;
  return Math.max(0.5, p99) * 1.05;
}

/** The k-th smallest value (as if sorted), found in linear time; reorders `a`. A sort of a large
 *  network's weights takes ~15 ms, and the Weights section's ruler makes seven of them. */
function kth(a: Float32Array, k: number): number {
  let lo = 0;
  let hi = a.length - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return a[k];
  }
  return a[k];
}

/** A round step (1, 2 or 5 times a power of ten) that cuts `range` into about `n` parts. */
export function niceStep(range: number, n = 4): number {
  const raw = range / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw * 0.999)!;
}

const W_MAX = 16;
const B_MAX = 2;
const SCHEMES: InitScheme[] = ["classic", "normal", "orthogonal", "student_t", "sparse", "xavier", "kaiming"];
const rulers = new Map<string, number>();

/** The ruler under a weights histogram: as long as the widest draw the pad can make for this network, in steps of 5. */
export function rulerMax(net: Net): number {
  const key = JSON.stringify(chainShapes(net));
  let r = rulers.get(key);
  if (r === undefined) {
    r = 6;
    for (const init of SCHEMES) r = Math.max(r, histRange(sampleWeights(net, { init, init_weight: W_MAX, init_bias: B_MAX, init_nu: 3, init_k: 4 })));
    r = Math.ceil(r / 5) * 5;
    rulers.set(key, r);
  }
  return r;
}

const glyphs = new Map<InitScheme, Float32Array>();
const GLYPH_NET: Net = { widths: [12, 32, 12], inputs: ["x", "y", "r"], image_inputs: [], z_dim: 0, fourier: false, fourier_dim: 0, output: "rgb", alpha: false, seed: 0 };

/** The shape of a draw for its tile: many draws, each weight times √(its inputs), so Normal at σw 1 is a
 *  unit normal. Draws the pad scales are brought to unit spread; fixed ones keep theirs. Classic shows
 *  its first layer (even), the others their later layers. */
export function glyphSample(scheme: InitScheme): Float32Array {
  let out = glyphs.get(scheme);
  if (out) return out;
  const shapes = chainShapes(GLYPH_NET);
  const values: number[] = [];
  for (let k = 0; k < 30; k++) {
    const w = sampleWeights({ ...GLYPH_NET, seed: 1000 + k }, { init: scheme, init_weight: 1, init_bias: 0 });
    let at = 0;
    shapes.forEach(({ rows, cols }, l) => {
      const keep = scheme === "classic" ? l === 0 : l > 0 && l < shapes.length - 1;
      if (keep) for (let i = 0; i < rows * cols; i++) values.push(w[at + i] * Math.sqrt(cols));
      at += rows * cols;
    });
  }
  const fixed = scheme === "classic" || scheme === "xavier" || scheme === "kaiming";
  const nonzero = values.filter((v) => v !== 0);
  const sd = fixed ? 1 : spread(nonzero) || 1;
  out = Float32Array.from(values, (v) => v / sd);
  glyphs.set(scheme, out);
  return out;
}

/** The theme colours [above zero, below zero] for weights, their change (Δ) and their gradients (∇). */
export function signColours(mode: "w" | "d" | "g"): [string, string] {
  return [`--c-${mode}pos`, `--c-${mode}neg`];
}
