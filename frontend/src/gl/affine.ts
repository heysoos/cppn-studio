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

/** Document point -> the sample space of the layer's mask. */
export function maskAffine(layer: Layer): Affine {
  if (!layer.mask) return IDENTITY;
  const own = localAffine(layer.mask.transform);
  return layer.mask.linked ? compose(own, localAffine(layer.transform)) : own;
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
export type Rendered = { toLocal: Affine; region: Region; asset?: string; invert?: boolean };

// A brush stroke can make the engine replace an image and its placement in one go (a mask redrawn
// the right way up, a pixel layer put back on the canvas). The new document arrives before the new
// raster, and the old raster only makes sense with the old placement: it is shown as it was
// rendered until the new one is here. While the image is the same, a raster follows its layer.

// Apply mask and Rasterize do the same to a live layer: its network's picture (no image behind it)
// becomes pixels on the canvas, placement reset and mask gone; undo turns them back. The old raster
// is shown as rendered, with the mask it was drawn with, until the new one is here.

/** Whether the raster on show was made from another picture than the layer holds now. */
export function pictureReplaced(layer: Layer, raster: Rendered): boolean {
  return raster.asset !== (layer.kind === "image" || layer.kind === "pixels" ? layer.asset : undefined);
}

/** Document point -> texture coordinate of a layer's cached raster. */
export function layerLookup(layer: Layer, raster: Rendered): Affine {
  return docToUv(raster.toLocal, pictureReplaced(layer, raster) ? raster.toLocal : localAffine(layer.transform), raster.region);
}

/** The same for a layer's cached mask raster, with whether to invert what is read from it. */
export function maskLookup(layer: Layer, raster: Rendered): { uv: Affine; invert: boolean } {
  const replaced = raster.asset !== undefined && raster.asset !== layer.mask?.asset;
  if (replaced) return { uv: docToUv(raster.toLocal, raster.toLocal, raster.region), invert: raster.invert ?? false };
  return { uv: docToUv(raster.toLocal, maskAffine(layer), raster.region), invert: layer.mask?.invert ?? false };
}

/** Column-major mat3 for a GLSL uniform. */
export function toMat3(m: Affine): Float32Array {
  return new Float32Array([m[0], m[1], 0, m[2], m[3], 0, m[4], m[5], 1]);
}
