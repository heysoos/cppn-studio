// 2D affine maths for re-projecting cached layer rasters. Mirrors net/coords.py in the engine.
import type { Affine, Layer, Region, Transform } from "../protocol";

export const IDENTITY: Affine = [1, 0, 0, 1, 0, 0];

/** Layer point -> document point (the engine's place_affine). */
export function placeAffine(t: Transform): Affine {
  const c = Math.cos(t.rotation);
  const s = Math.sin(t.rotation);
  return [c * t.scale_x, s * t.scale_x, -s * t.scale_y, c * t.scale_y, t.tx, t.ty];
}

/** Document point -> layer-space point (the engine's to_layer_space). */
export function localAffine(t: Transform): Affine {
  if (t.scale_x === t.scale_y) {
    const c = Math.cos(-t.rotation) / t.scale_x;
    const s = Math.sin(-t.rotation) / t.scale_x;
    return [c, s, -s, c, -(c * t.tx - s * t.ty), -(s * t.tx + c * t.ty)];
  }
  return invert(placeAffine(t));
}

/** The layer's overall size: the geometric mean of its two scales (what the Scale setting shows). */
export function sizeOf(t: Transform): number {
  return Math.sqrt(Math.abs(t.scale_x * t.scale_y));
}

/** `t` resized to an overall size of `size`, its stretch and flips kept. */
export function withSize(t: Transform, size: number): Transform {
  const k = size / (sizeOf(t) || 1);
  return { ...t, scale_x: t.scale_x * k, scale_y: t.scale_y * k };
}

/** The transform of a layer -> document affine (the engine's from_affine; a shear is dropped). */
export function fromAffine(m: Affine): Transform {
  const [a, b, c, d, e, f] = m;
  const rotation = Math.atan2(b, a);
  const [cr, sr] = [Math.cos(rotation), Math.sin(rotation)];
  return { tx: e, ty: f, rotation, scale_x: Math.hypot(a, b), scale_y: -sr * c + cr * d };
}

/** The identity placement. */
export const PLACED: Transform = { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 };

/** The affine that applies `inner` first, then `outer`. */
export function compose(outer: Affine, inner: Affine): Affine {
  const [a1, b1, c1, d1, e1, f1] = outer;
  const [a2, b2, c2, d2, e2, f2] = inner;
  return [a1 * a2 + c1 * b2, b1 * a2 + d1 * b2, a1 * c2 + c1 * d2, b1 * c2 + d1 * d2, a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1];
}

export function invert(m: Affine): Affine {
  const [a, b, c, d, e, f] = m;
  const det = a * d - b * c;
  return [d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det];
}

export function apply(m: Affine, x: number, y: number): [number, number] {
  return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
}

/** Document point -> the sample space of the layer's mask. A layer without one is given one that goes
 * with it by the first stroke on its mask, shown before the engine has made it. */
export function maskAffine(layer: Layer): Affine {
  if (!layer.mask) return layer.kind === "group" ? IDENTITY : localAffine(layer.transform);
  const own = localAffine(layer.mask.transform);
  // a group's own placement is for its effects: its mask is placed by itself, and moved with what it holds
  return layer.mask.linked && layer.kind !== "group" ? compose(own, localAffine(layer.transform)) : own;
}

/**
 * Where to look in a raster rendered under `rendered` to show the layer under `current`.
 * For a document point p, the content now at p sat at q = rendered^-1(current(p)) when the raster was made.
 */
export function reproject(rendered: Affine, current: Affine): Affine {
  return compose(invert(rendered), current);
}

/** Document point -> texture coordinate within the region a raster covers. */
export function regionUv(region: Region): Affine {
  const w = region.x1 - region.x0;
  const h = region.y1 - region.y0;
  return [1 / w, 0, 0, 1 / h, -region.x0 / w, -region.y0 / h];
}

export function docToUv(rendered: Affine, current: Affine, region: Region): Affine {
  return compose(regionUv(region), reproject(rendered, current));
}

/** Whether all of a rectangle of the document finds texels in a raster looked up by `lookup` (document
 * point -> texture coordinate). */
export function covers(lookup: Affine, x0: number, y0: number, x1: number, y1: number): boolean {
  const on = (v: number) => v >= -1e-6 && v <= 1 + 1e-6;
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].every(([x, y]) => apply(lookup, x, y).every(on));
}

/** What is known about a cached raster: where and under which placement it was rendered, and from which image. */
export type Rendered = { toLocal: Affine; region: Region; asset?: string; moved?: Moved; flip?: boolean };

// A layer's picture follows its layer: moved, turned or flipped, the raster on hand is drawn there at once.
// Some edits change what is in a layer and its placement together (Apply mask and Rasterize draw the
// placement into the pixels and reset it; painting a stretched or inverted mask redraws it on the canvas).
// The new document is here before the new raster, and what is shown must not jump: the raster then goes on
// from where it was, `from` as the edit reset the placement `to`, and every move after that moves it.

/** The placement a raster had when an edit changed it under the raster, and what it was changed to. */
export type Moved = { from: Affine; to: Affine; was?: Transform; now?: Transform };

const through = (moved: Moved | undefined, current: Affine): Affine => (moved ? compose(moved.from, compose(invert(moved.to), current)) : current);

/** Whether two placements come to the same. */
export function near(a: Affine, b: Affine): boolean {
  const size = Math.max(1e-12, ...a.map(Math.abs));
  return a.every((v, i) => Math.abs(v - b[i]) <= 1e-9 * size);
}

const sameTransform = (a: Transform, b: Transform) => (Object.keys(a) as (keyof Transform)[]).every((k) => a[k] === b[k]);

/** Document point -> the space of the layer the raster was drawn in, with the layer placed as it now is. */
export function layerSpace(layer: Layer, raster: Rendered): Affine {
  return through(raster.moved, localAffine(layer.transform));
}

/** The placement a layer's raster is shown under: the layer's, but for one an edit reset (see Moved). */
export function placementNow(layer: Layer, raster: Rendered): Transform {
  const { moved } = raster;
  if (!moved) return layer.transform;
  if (moved.was && moved.now && sameTransform(layer.transform, moved.now)) return moved.was;
  return fromAffine(invert(layerSpace(layer, raster)));
}

/** Document point -> texture coordinate of a layer's cached raster. */
export function layerLookup(layer: Layer, raster: Rendered): Affine {
  return docToUv(raster.toLocal, layerSpace(layer, raster), raster.region);
}

export function maskSpace(layer: Layer, raster: Rendered): Affine {
  return through(raster.moved, maskAffine(layer));
}

/** The same for a layer's cached mask raster, with whether to invert what is read from it. */
export function maskLookup(layer: Layer, raster: Rendered): { uv: Affine; invert: boolean } {
  return { uv: docToUv(raster.toLocal, maskSpace(layer, raster), raster.region), invert: (layer.mask?.invert ?? false) !== !!raster.flip };
}

/** The image behind a layer's picture; undefined for a live layer's. */
export const imageOf = (layer: Layer): string | undefined => (layer.kind === "image" || layer.kind === "pixels" ? layer.asset : undefined);

/** A layer's raster once the document has changed from one to the other: a new image behind it with a
 *  new placement does not move it. (A stroke, a fill and a clear keep the placement.) */
export function pictureAfter<R extends Rendered>(raster: R, before: Layer, after: Layer): R & Rendered {
  if (imageOf(before) === imageOf(after)) return raster;
  const settled = raster.moved ? { ...raster, moved: undefined } : raster;
  if (imageOf(after) === raster.asset) return settled; // the picture of this very image
  const [from, to] = [layerSpace(before, raster), localAffine(after.transform)];
  return near(from, to) ? settled : { ...raster, moved: { from, to, was: placementNow(before, raster), now: after.transform } };
}

/** The same for its mask's raster. `frozen`: the mask went into the layer's pixels (Apply mask), whose
 *  picture on hand is still the one from before. Null when the mask is gone. */
export function maskAfter<R extends Rendered & { frozen?: boolean }>(raster: R, before: Layer, after: Layer): (R & Rendered & { frozen?: boolean }) | null {
  if (!before.mask && !after.mask) return raster;
  if (before.mask && after.mask && before.mask.asset === after.mask.asset) return raster;
  if (!after.mask && imageOf(before) === imageOf(after)) return null; // deleted, or its making undone
  if (after.mask && after.mask.asset === raster.asset) return { ...raster, moved: undefined, flip: false, frozen: false };
  const inverted = (before.mask?.invert ?? false) !== !!raster.flip;
  const [from, to] = [maskSpace(before, raster), maskAffine(after)];
  return { ...raster, moved: near(from, to) ? undefined : { from, to }, flip: inverted !== (after.mask?.invert ?? false), frozen: !after.mask };
}

/** Column-major mat3 for a GLSL uniform. */
export function toMat3(m: Affine): Float32Array {
  return new Float32Array([m[0], m[1], 0, m[2], m[3], 0, m[4], m[5], 1]);
}
