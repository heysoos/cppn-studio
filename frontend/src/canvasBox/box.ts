// The box round the canvas: where a drag of a side, a corner or the inside takes it. Boxes are in the
// canvas's own pixels, its top left at 0, 0.
import { land, stepAt, type Landed, type Unit } from "./sizes";

export type Rect = { x: number; y: number; w: number; h: number };
/** What a handle moves: x then y, -1 the left or top side, 1 the right or bottom, 0 neither. Corners first, clockwise. */
export const HANDLES = [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]] as const;
export const INSIDE = -1;
export const LEAST = 16; // pixels a side, at the least

/** Where `w` by `h` lies when `handle` of `from` is dragged: the other side stays put, or with `centre` the middle. */
export function place(from: Rect, w: number, h: number, handle: number, centre: boolean): Rect {
  const [dx, dy] = HANDLES[handle];
  const at = (p: number, was: number, now: number, dir: number) => (centre || dir === 0 ? p + (was - now) / 2 : dir > 0 ? p : p + was - now);
  return { x: at(from.x, from.w, w, dx), y: at(from.y, from.h, h, dy), w, h };
}

/** Whole pixels, the sides that stay put staying put. */
function whole(r: Rect, from: Rect, handle: number, centre: boolean): Rect {
  const [w, h] = [Math.max(LEAST, Math.round(r.w)), Math.max(LEAST, Math.round(r.h))];
  const { x, y } = place(from, w, h, handle, centre);
  return { x: Math.round(x), y: Math.round(y), w, h };
}

export type Mods = { keep: boolean; centre: boolean; snap: boolean };
/** `per`: pixels a unit; `scale`: screen pixels a canvas pixel. */
export type Ruler = { unit: Unit; per: number; scale: number };

/** The box once `handle` (or the INSIDE) of `from` is dragged `dx`, `dy` canvas pixels, and the stop it is on. */
export function drag(from: Rect, handle: number, dx: number, dy: number, mods: Mods, { unit, per, scale }: Ruler): { rect: Rect; on: Landed | null } {
  if (handle === INSIDE) {
    if (mods.keep) [dx, dy] = Math.abs(dx) > Math.abs(dy) ? [dx, 0] : [0, dy];
    const step = mods.snap ? stepAt(unit, per * scale) * per : 1;
    return { rect: { ...from, x: Math.round(from.x + Math.round(dx / step) * step), y: Math.round(from.y + Math.round(dy / step) * step) }, on: null };
  }
  const dir = HANDLES[handle];
  const both = mods.centre ? 2 : 1;
  let [w, h] = [Math.max(LEAST, from.w + dir[0] * dx * both), Math.max(LEAST, from.h + dir[1] * dy * both)];
  if (mods.keep) {
    const along = dir[0] && dir[1] ? (w * from.w + h * from.h) / (from.w ** 2 + from.h ** 2) : dir[0] ? w / from.w : h / from.h;
    const k = Math.max(along, LEAST / Math.min(from.w, from.h));
    [w, h] = [from.w * k, from.h * k];
  }
  const on: Landed = mods.snap
    ? land(w / per, h / per, { dir, from: { w: from.w / per, h: from.h / per }, keep: mods.keep, unit, scale: per * scale, reach: (per * scale) / both })
    : { w: w / per, h: h / per, on: "free" };
  return { rect: whole({ ...from, w: on.w * per, h: on.h * per }, from, handle, mods.centre), on };
}

/** Where a handle sits. */
export const spot = (r: Rect, handle: number): [number, number] => [r.x + (r.w * (HANDLES[handle][0] + 1)) / 2, r.y + (r.h * (HANDLES[handle][1] + 1)) / 2];

/** The handle nearest a point, no further than `within`; -1 for none. */
export function handleAt(r: Rect, x: number, y: number, within = Infinity): number {
  let [best, least] = [-1, within];
  HANDLES.forEach((_, n) => {
    const [hx, hy] = spot(r, n);
    const d = Math.hypot(hx - x, hy - y);
    if (d < least) [best, least] = [n, d];
  });
  return best;
}
