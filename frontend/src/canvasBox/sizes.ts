// The good sizes for a canvas, and which of them a size being dragged lands on.

export type Unit = "in" | "px";
export type Size = { w: number; h: number; name?: string };
export type Ratio = readonly [number, number];
/** What a size landed on: a named one, a common shape, the grid's step, or nothing. */
export type Landed = Size & { on: "size" | "shape" | "grid" | "free"; ratio?: Ratio };

type Stops = { steps: number[]; whole: number; most: number; named: [number, number, string][] };
const MM = 1 / 25.4;

/** Lengths are in the unit. `steps`: what the grid may count in; `whole`: what a common shape's sides are multiples of. */
export const STOPS: Record<Unit, Stops> = {
  in: {
    steps: [0.25, 0.5, 1, 2, 6, 12, 24, 48],
    whole: 1,
    most: 96,
    named: [
      [24, 36, "24 × 36 poster"], [18, 24, "18 × 24 poster"], [12, 18, "12 × 18"], [11, 14, "11 × 14"], [16, 20, "16 × 20"], [20, 30, "20 × 30"], [27, 40, "27 × 40"], [8, 10, "8 × 10"],
      [15, 18, "T-shirt 15 × 18"], [12, 16, "T-shirt 12 × 16"], [12, 12, "Square 12"], [24, 24, "Square 24"],
      [210 * MM, 297 * MM, "A4"], [297 * MM, 420 * MM, "A3"], [420 * MM, 594 * MM, "A2"], [594 * MM, 841 * MM, "A1"], [841 * MM, 1189 * MM, "A0"],
    ],
  },
  px: {
    steps: [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
    whole: 8,
    most: 16384,
    named: [
      [1280, 720, "HD"], [1920, 1080, "Full HD"], [2560, 1440, "QHD"], [3840, 2160, "4K"], [7680, 4320, "8K"], [1080, 1080, "Square 1080"], [2160, 2160, "Square 2160"], [1080, 1350, "Post 4:5"],
      [3000, 2000, "3000 × 2000"], [1024, 1024, "Square 1024"], [2048, 2048, "Square 2048"], [4096, 4096, "Square 4096"],
    ],
  },
};

const flipped = (name: string) => name.replace(/([\d.]+) × ([\d.]+)/, "$2 × $1");
/** Every named size, both ways up. */
export const NAMED: Record<Unit, Required<Size>[]> = (() => {
  const both = (unit: Unit) => STOPS[unit].named.flatMap(([w, h, name]) => (w === h ? [{ w, h, name }] : [{ w, h, name }, { w: h, h: w, name: flipped(name) }]));
  return { in: both("in"), px: both("px") };
})();

export const RATIOS: Ratio[] = ([[1, 1], [5, 4], [4, 3], [3, 2], [16, 9], [2, 1]] as [number, number][]).flatMap(([a, b]) => (a === b ? [[a, b] as const] : [[a, b] as const, [b, a] as const]));

const near = (a: number, b: number, part = 1e-6) => Math.abs(a - b) <= part * Math.max(Math.abs(a), Math.abs(b));
export const ratioOf = (w: number, h: number): Ratio | undefined => RATIOS.find(([a, b]) => near(w / h, a / b, 2e-3));
/** The named size this is, to the pixel (`per` pixels a unit). */
export const nameOf = (w: number, h: number, unit: Unit, per: number): string | undefined => NAMED[unit].find((z) => Math.abs(z.w - w) * per < 0.75 && Math.abs(z.h - h) * per < 0.75)?.name;

const LINE_GAP = 11; // screen pixels: the grid's lines are never closer than this
/** The step the grid counts in when one unit is `scale` screen pixels. */
export const stepAt = (unit: Unit, scale: number): number => STOPS[unit].steps.find((s) => s * scale >= LINE_GAP) ?? STOPS[unit].steps.at(-1)!;

/** Sizes of a common shape with whole sides, no closer together than the grid's step. */
function shapes(unit: Unit, step: number, only?: Ratio): (Size & { ratio: Ratio })[] {
  const { whole, most } = STOPS[unit];
  const out: (Size & { ratio: Ratio })[] = [];
  for (const ratio of only ? [only] : RATIOS) {
    const [a, b] = ratio;
    const k = Math.max(1, Math.ceil(step / Math.min(a, b) / whole - 1e-9)) * whole;
    for (let n = k; n * Math.max(a, b) <= most; n += k) out.push({ w: a * n, h: b * n, ratio });
  }
  return out;
}

const PULL = { size: 16, shape: 10 }; // screen pixels a stop pulls from

export type Pull = {
  /** Which sides move: x and y, 0 for one that stays. */
  dir: readonly [number, number];
  /** The size the drag began with; its proportions are what `keep` keeps. */
  from: Size;
  keep: boolean;
  unit: Unit;
  /** Screen pixels a unit: what the grid shows. */
  scale: number;
  /** Screen pixels the handle moves for a unit of size: half of `scale` when both sides move. */
  reach: number;
};

/** The size that `w` by `h` lands on, in the unit: a named one, else a common shape, else the grid's step. */
export function land(w: number, h: number, { dir, from, keep, unit, scale, reach }: Pull): Landed {
  const free: readonly [number, number] = keep ? [1, 1] : dir;
  const closest = <S extends Size>(list: S[], within: number): S | null => {
    let [best, least] = [null as S | null, within];
    for (const s of list) {
      const d = Math.hypot(free[0] ? s.w - w : 0, free[1] ? s.h - h : 0) * reach;
      if (d < least) [best, least] = [s, d];
    }
    return best;
  };
  const step = stepAt(unit, scale);
  const reachable = (s: Size) => (keep ? near(s.w / s.h, from.w / from.h, 2e-3) : (free[0] || near(s.w, from.w)) && (free[1] || near(s.h, from.h)));
  const size = closest(NAMED[unit].filter(reachable), PULL.size);
  if (size) return { ...size, on: "size" };
  const whole = (v: number) => Math.max(step, Math.round(v / step) * step);
  if (keep) {
    const ratio = ratioOf(from.w, from.h);
    const clean = ratio && closest(shapes(unit, step, ratio), Infinity);
    if (clean) return { ...clean, on: "shape" };
    const k = from.w >= from.h ? whole(w) / from.w : whole(h) / from.h;
    return { w: from.w * k, h: from.h * k, on: "grid" };
  }
  const list = free[0] && free[1] ? shapes(unit, step) : RATIOS.map((ratio) => (free[0] ? { w: (h * ratio[0]) / ratio[1], h, ratio } : { w, h: (w * ratio[1]) / ratio[0], ratio }));
  const shape = closest(list, PULL.shape);
  if (shape) return { ...shape, on: "shape" };
  return { w: free[0] ? whole(w) : w, h: free[1] ? whole(h) : h, on: "grid" };
}
