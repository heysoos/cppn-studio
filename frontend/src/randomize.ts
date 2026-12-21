// Randomise explores architectures, not just weights:
// a random number of layers with log-uniform widths, scaled down until the weight count fits a
// budget. Locked layers keep their width and position.
export const MAX_LAYERS = 8;
export const MIN_WIDTH = 3;
/** Rolled layers are never narrower than this: very thin layers mostly make flat pictures. */
export const MIN_ROLLED_WIDTH = 8;
export const MAX_WIDTH = 512;
/** About the default network's size: big enough for detail, quick enough to preview. */
export const WEIGHT_BUDGET = 110_000;

type Rng = () => number;

export function paramCount(widths: number[], nInputs: number, zDim: number, outputs = 3): number {
  let n = (nInputs + zDim) * widths[0];
  for (let i = 0; i + 1 < widths.length; i++) n += (widths[i] + 1) * widths[i + 1];
  return n + widths[widths.length - 1] * outputs;
}

function pick<T>(xs: readonly T[], weights: number[], rng: Rng): T {
  let r = rng() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < xs.length; i++) {
    r -= weights[i];
    if (r <= 0) return xs[i];
  }
  return xs[xs.length - 1];
}

const logUniform = (lo: number, hi: number, rng: Rng) => Math.exp(Math.log(lo) + rng() * (Math.log(hi) - Math.log(lo)));

/**
 * Random hidden-layer widths. `fixed` maps a layer index to a width that must stay; the stack is
 * at least deep enough to hold the deepest fixed layer, and only the free layers are scaled to fit.
 */
export function randomWidths(nInputs: number, zDim: number, fixed: Map<number, number> = new Map(), rng: Rng = Math.random, budget = WEIGHT_BUDGET): number[] {
  const counts = [1, 3, 4, 3, 1.5, 0.8, 0.4, 0.2];
  const deepest = Math.max(-1, ...fixed.keys()) + 1;
  const n = Math.min(MAX_LAYERS, Math.max(deepest, pick([1, 2, 3, 4, 5, 6, 7, 8], counts, rng)));
  let widths = Array.from({ length: n }, (_, i) => fixed.get(i) ?? Math.round(logUniform(MIN_ROLLED_WIDTH, MAX_WIDTH, rng)));
  const free = widths.map((_, i) => i).filter((i) => !fixed.has(i));
  for (let guard = 0; free.length > 0 && paramCount(widths, nInputs, zDim) > budget && guard < 40; guard++) {
    const k = 0.97 / Math.sqrt(paramCount(widths, nInputs, zDim) / budget);
    widths = widths.map((w, i) => (free.includes(i) ? Math.max(MIN_ROLLED_WIDTH, Math.floor(w * k)) : w));
    if (free.every((i) => widths[i] === MIN_ROLLED_WIDTH)) break;
  }
  return widths;
}

/** A standard-normal latent vector. */
export function randomLatent(n: number, rng: Rng = Math.random): number[] {
  return Array.from({ length: n }, () => {
    const u = rng() || 1e-9;
    return +(Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng())).toFixed(4);
  });
}
