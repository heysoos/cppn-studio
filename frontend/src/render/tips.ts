// Brush tips, stamped exactly as the engine stamps them (src/cppn_studio/paint/tips.py): the same
// dab placement, the same random numbers and the same falloff, so what the canvas shows while a
// stroke is drawn is what the engine paints. tests/fixtures/strokes.json holds both to it.

export type TipShape = "round" | "chalk" | "spatter";
/** `angle` in degrees; `spacing` and `scatter` are fractions of the brush's diameter. */
export type Tip = { shape: TipShape; hardness: number; angle: number; roundness: number; spacing: number; scatter: number };
export type TipName = "hard" | "soft" | "airbrush" | "flat" | "calligraphy" | "chalk" | "spatter";

const ROUND: Tip = { shape: "round", hardness: 1, angle: 0, roundness: 1, spacing: 0.04, scatter: 0 };
export const TIP_NAMES: TipName[] = ["hard", "soft", "airbrush", "flat", "calligraphy", "chalk", "spatter"];
export const TIP_PRESETS: Record<TipName, { tip: Tip; flow: number }> = {
  hard: { tip: { ...ROUND, hardness: 1 }, flow: 1 },
  soft: { tip: { ...ROUND, hardness: 0 }, flow: 1 },
  airbrush: { tip: { ...ROUND, hardness: 0, spacing: 0.05 }, flow: 0.08 },
  flat: { tip: { ...ROUND, hardness: 0.8, roundness: 0.3, spacing: 0.04 }, flow: 1 },
  calligraphy: { tip: { ...ROUND, hardness: 1, angle: 45, roundness: 0.15, spacing: 0.03 }, flow: 1 },
  chalk: { tip: { ...ROUND, shape: "chalk", hardness: 0.6, spacing: 0.06 }, flow: 1 },
  spatter: { tip: { ...ROUND, shape: "spatter", hardness: 0.9, spacing: 0.6, scatter: 0.4 }, flow: 1 },
};
export const TIP_LABELS: Record<TipName, string> = {
  hard: "Hard round",
  soft: "Soft round",
  airbrush: "Airbrush",
  flat: "Flat",
  calligraphy: "Calligraphy",
  chalk: "Chalk",
  spatter: "Spatter",
};

const MIN_STEP = 0.25;
const SPATTER_DROPS = 5;
const CHALK_CELLS = 4;

export function hash32(a: number, b: number, c: number): number {
  let h = (Math.imul(a | 0, 0x9e3779b1) + Math.imul(b | 0, 0x85ebca77) + Math.imul(c | 0, 0xc2b2ae3d)) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/** A number in [0, 1) for dab `i`, draw `k` of a stroke. */
export function rand(seed: number, i: number, k: number): number {
  return hash32(seed, i, k) / 4294967296;
}

/** The plain line brush's profile at distance `d`; `pixel` is the distance to an ellipse's edge in pixels. */
function falloff(d: number, radius: number, hardness: number, pixel?: number, rho = 1): number {
  const soft = radius * (1 - hardness);
  if (soft * rho <= 1) return Math.min(1, Math.max(0, (pixel ?? radius - d) + 0.5));
  const c = Math.min(1, Math.max(0, (radius - d) / soft));
  return c * c * (3 - 2 * c);
}

/** Coverage of dab `index` at (dx, dy) pixels from its centre, chalk's grain not included. */
export function dabCoverage(dx: number, dy: number, radius: number, tip: Tip, index: number, seed: number): number {
  if (tip.shape === "spatter") {
    let out = 0;
    for (let k = 0; k < SPATTER_DROPS; k++) {
      const turn = 2 * Math.PI * rand(seed, index, 10 + 3 * k);
      const far = 0.8 * radius * Math.sqrt(rand(seed, index, 11 + 3 * k));
      const size = radius * (0.08 + 0.17 * rand(seed, index, 12 + 3 * k));
      out = Math.max(out, falloff(Math.hypot(dx - far * Math.cos(turn), dy - far * Math.sin(turn)), size, tip.hardness));
    }
    return out;
  }
  const turn = (tip.angle * Math.PI) / 180;
  const cos = Math.cos(turn);
  const sin = Math.sin(turn);
  const u = dx * cos + dy * sin;
  const v = -dx * sin + dy * cos;
  const rho = Math.max(tip.roundness, 0.05);
  if (rho >= 1) return falloff(Math.sqrt(u * u + v * v), radius, tip.hardness);
  const d = Math.sqrt(u * u + (v / rho) ** 2);
  const grows = Math.sqrt(u * u + (v * v) / rho ** 4);
  const pixel = (radius - d) * (grows > 1e-9 ? d / grows : 1);
  return falloff(d, radius, tip.hardness, pixel, rho);
}

function valueNoise(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  let fx = x - ix;
  let fy = y - iy;
  fx = fx * fx * (3 - 2 * fx);
  fy = fy * fy * (3 - 2 * fy);
  const corner = (dx: number, dy: number) => hash32(ix + dx, iy + dy, seed) / 4294967296;
  const top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * fx;
  const bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * fx;
  return top + (bottom - top) * fy;
}

/** Chalk's grain at a pixel centre: fixed to the stroke (its first point), so dabs do not fill it in. */
export function chalkGrain(x: number, y: number, origin: [number, number], radius: number, seed: number): number {
  const gx = ((x - origin[0]) / radius) * CHALK_CELLS;
  const gy = ((y - origin[1]) / radius) * CHALK_CELLS;
  const n = 0.65 * valueNoise(gx, gy, seed) + 0.35 * valueNoise(gx * 2.7 + 17, gy * 2.7 + 5, seed + 1);
  return Math.min(1, Math.max(0, (n - 0.3) * 3));
}

export type Box = { x0: number; y0: number; x1: number; y1: number };

/**
 * A stroke stamped into a (width, height) buffer as it is drawn: `lineTo` places the dabs along
 * each new piece of the line, `finish` the last one at its end. `at(i)` is the coverage of pixel i.
 */
export class Stamper {
  readonly cover: Float32Array;
  private last: [number, number];
  private travelled = 0;
  private index = 0;
  private readonly step: number;
  private readonly pad: number;

  constructor(
    readonly width: number,
    readonly height: number,
    readonly radius: number,
    readonly tip: Tip,
    readonly flow: number,
    readonly seed: number,
    readonly origin: [number, number],
  ) {
    this.cover = new Float32Array(width * height);
    this.last = [origin[0], origin[1]];
    this.step = Math.max(tip.spacing * 2 * radius, MIN_STEP);
    this.pad = Math.ceil(radius * (tip.shape === "spatter" ? 1.1 : 1)) + 2;
    this.flow = Math.min(1, Math.max(0, flow));
    this.dab(origin[0], origin[1]);
  }

  /** The part of the buffer the stroke has touched so far. */
  box: Box = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
  private fresh: Box | null = null;

  /** The part touched since the last call, or null: what to draw again. */
  takeFresh(): Box | null {
    const fresh = this.fresh;
    this.fresh = null;
    return fresh;
  }

  lineTo(x: number, y: number): void {
    const [ax, ay] = this.last;
    const length = Math.hypot(x - ax, y - ay);
    if (length <= 0) return;
    let at = this.step - this.travelled;
    while (at <= length) {
      this.dab(ax + ((x - ax) * at) / length, ay + ((y - ay) * at) / length);
      at += this.step;
    }
    this.travelled = length - (at - this.step);
    this.last = [x, y];
  }

  /** The last dab, at the end of the line, unless one is there already. */
  finish(): void {
    if (this.travelled > 1e-9) this.dab(this.last[0], this.last[1]);
    this.travelled = 0;
  }

  /** The stroke's coverage at pixel i, chalk's grain included. */
  at(i: number): number {
    const c = this.cover[i];
    if (this.tip.shape !== "chalk" || c === 0) return c;
    const x = i % this.width;
    const y = (i - x) / this.width;
    return c * chalkGrain(x + 0.5, y + 0.5, this.origin, this.radius, this.seed);
  }

  private dab(x: number, y: number): void {
    const { tip, radius, seed, width, height, cover, pad, flow } = this;
    const i = this.index++;
    let cx = x;
    let cy = y;
    if (tip.scatter > 0) {
      const turn = 2 * Math.PI * rand(seed, i, 0);
      const far = tip.scatter * 2 * radius * Math.sqrt(rand(seed, i, 1));
      cx += far * Math.cos(turn);
      cy += far * Math.sin(turn);
    }
    const ix = Math.floor(cx) - pad;
    const iy = Math.floor(cy) - pad;
    const x0 = Math.max(0, ix);
    const y0 = Math.max(0, iy);
    const x1 = Math.min(width, ix + 2 * pad + 1);
    const y1 = Math.min(height, iy + 2 * pad + 1);
    if (x1 <= x0 || y1 <= y0) return;
    for (let py = y0; py < y1; py++) {
      const dy = py + 0.5 - cy;
      for (let px = x0; px < x1; px++) {
        const k = py * width + px;
        const s = cover[k];
        if (s >= 1) continue; // covered in full already: no dab adds to it
        const c = dabCoverage(px + 0.5 - cx, dy, radius, tip, i, seed);
        if (c <= 0) continue;
        if (flow >= 1) {
          if (c > s) cover[k] = c;
        } else if (c > s) cover[k] = s + flow * (c - s);
      }
    }
    const grow = (b: Box): Box => ({ x0: Math.min(b.x0, x0), y0: Math.min(b.y0, y0), x1: Math.max(b.x1, x1), y1: Math.max(b.y1, y1) });
    this.box = grow(this.box);
    this.fresh = this.fresh ? grow(this.fresh) : { x0, y0, x1, y1 };
  }
}

/** A whole stroke's coverage, rows from the top: what the engine's `stamp_coverage` gives. */
export function stampCoverage(width: number, height: number, points: [number, number][], radius: number, tip: Tip, flow: number, seed: number): Float32Array {
  const s = new Stamper(width, height, radius, tip, flow, seed, points[0]);
  for (const p of points.slice(1)) s.lineTo(p[0], p[1]);
  s.finish();
  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) out[i] = s.at(i);
  return out;
}
