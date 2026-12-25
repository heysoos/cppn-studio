// An effect's settings turned into shader uniforms: the twin of the engine's effects/base.py `resolve`.
// Sizes become pixels, angles pixel-grid orientations, points (col, row) of the region's pixels,
// curves a lookup table and each channel's tone.
import { curveOn, curvesTable, CURVE_LUT_SIZE } from "../gl/curves";
import type { Curves, Effect, EffectParam, EffectReach, EffectSpec, Layer, Region, Transform } from "../protocol";
import { sizeOf } from "../gl/affine";
import { paramValue } from "./catalogue";

/** A lookup table for a sampler uniform: RGBA floats, `width` x `height`; the same `key`, the same table. */
export type Lut = { data: Float32Array; width: number; height: number; key: string };
export type Uniforms = Record<string, number | number[] | Lut>;
type Value = Effect["params"][string];

/** A curves setting as tone_curve/effect.glsl reads it: `p_<name>` the table, then All's 2^exposure
 *  and contrast and whether it has a curve, then the same for r, g, b, a. */
function curvesUniforms(name: string, value: unknown): Uniforms {
  const curves: Curves = value && typeof value === "object" && !Array.isArray(value) ? (value as Curves) : {};
  const rgba = (["r", "g", "b", "a"] as const).map((ch) => curves[ch]);
  const all = curves.all;
  return {
    [`p_${name}`]: { data: curvesTable(curves), width: CURVE_LUT_SIZE, height: 2, key: JSON.stringify(curves) },
    [`p_${name}_all`]: [2 ** (all?.exposure ?? 0), all?.contrast ?? 0],
    [`p_${name}_all_on`]: curveOn(all) ? 1 : 0,
    [`p_${name}_exposure`]: rgba.map((c) => 2 ** (c?.exposure ?? 0)),
    [`p_${name}_contrast`]: rgba.map((c) => c?.contrast ?? 0),
    [`p_${name}_on`]: rgba.map((c) => (curveOn(c) ? 1 : 0)),
  };
}

function clampAmount(p: EffectParam, v: number): number {
  if (p.step && p.min !== null) v = p.min + Math.round((v - p.min) / p.step) * p.step;
  if (p.min !== null) v = Math.max(p.min, v);
  if (p.max !== null) v = Math.min(p.max, v);
  return v;
}

function hexToRgb(value: string): number[] {
  const v = value.replace(/^#/, "");
  return [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16) / 255);
}

/** The canvas's short side in canvas units: 2 (the height) unless the canvas is portrait. Effect sizes are shares of it. */
export function shortSide(canvas: { width_px: number; height_px: number }): number {
  return 2 * Math.min(canvas.width_px / canvas.height_px, 1);
}

/** Fill defaults, clamp to ranges and convert by unit; uniforms are named `p_<name>`. `short` is the canvas's short side (see shortSide),
 *  times the layer's effect_scale; `origin` where patterns laid on the document start (Canvas.origin). */
export function resolveParams(
  spec: EffectSpec,
  params: Record<string, Value>,
  region: Region,
  transform: Transform,
  short: number,
  origin: readonly number[] = [0, 0],
): Uniforms {
  const dx = (region.x1 - region.x0) / region.width;
  const dy = (region.y1 - region.y0) / region.height;
  const c = Math.cos(transform.rotation);
  const s = Math.sin(transform.rotation);
  const out: Uniforms = {};
  for (const p of spec.params) {
    const v = paramValue(spec.params, p, params);
    let r: number | number[];
    if (p.kind === "curves") {
      Object.assign(out, curvesUniforms(p.name, v));
      continue;
    } else if (p.kind === "amount") {
      r = clampAmount(p, Number(v));
      if (p.unit === "size") r = (r * short * sizeOf(transform)) / dx;
      else if (p.unit === "angle") r = r + transform.rotation;
    } else if (p.kind === "choice") {
      const i = p.choices.indexOf(v as string);
      r = i >= 0 ? i : Math.max(0, p.choices.indexOf(p.default as string));
    } else if (p.kind === "flag") {
      r = v ? 1 : 0;
    } else if (p.kind === "colour") {
      r = hexToRgb(v as string);
    } else {
      const [px, py] = v as number[];
      const x = transform.tx + c * transform.scale_x * px - s * transform.scale_y * py;
      const y = transform.ty + s * transform.scale_x * px + c * transform.scale_y * py;
      r = [(x - region.x0) / dx, (y - region.y0) / dy];
    }
    out[`p_${p.name}`] = r;
  }
  // where the document's patterns start, its (0, 0) unless the canvas was reframed, falls in the region's pixels: Grain, Pixelate, Halftone and Dither lay their pattern on it
  out.p_doc_origin = [(origin[0] - region.x0) / dx, (origin[1] - region.y0) / dy];
  return out;
}

/**
 * Whether a layer's picture with its effects, made under the placement `was`, can be placed as it is
 * under `now` and show what the engine would draw. A move, a turn and an even scale carry an effect's
 * sizes, angles and points along; a stretch or a flip would stretch and flip the effect itself, and a
 * pattern laid on the document stays where it is.
 */
export function effectsFollow(stack: Effect[], catalogue: Record<string, EffectSpec>, was: Transform, now: Transform): boolean {
  if (was === now || (Object.keys(was) as (keyof Transform)[]).every((k) => was[k] === now[k])) return true;
  const k = now.scale_x / was.scale_x;
  const even = k > 0 && Math.abs(now.scale_y / was.scale_y - k) <= 1e-9 * k;
  return stack.every((e) => {
    const spec = e.enabled ? catalogue[e.kind] : undefined;
    if (!spec) return true;
    if (spec.passes.some((p) => p.includes("p_doc_origin"))) return false;
    return even || (spec.local && !spec.params.some((p) => p.kind === "point" || p.unit === "size" || p.unit === "angle"));
  });
}

function reachOf(reach: EffectReach, params: Record<string, number>): number {
  if (reach === 0) return 0;
  if (reach === "inf") return Infinity;
  let value = reach.factor * params[reach.param];
  if (reach.plus) value += Math.abs(params[reach.plus]);
  return value;
}

/**
 * How far (canvas units) a stack of effects reads from, summed over the enabled, known ones;
 * Infinity if any reads anywhere. The twin of the engine's registry.stack_reach.
 */
export function stackReach(effects: Effect[], catalogue: Record<string, EffectSpec>): number {
  let total = 0;
  for (const e of effects) {
    const spec = catalogue[e.kind];
    if (!e.enabled || !spec) continue;
    const params: Record<string, number> = {};
    for (const p of spec.params) {
      const v = paramValue(spec.params, p, e.params);
      params[p.name] = p.kind === "amount" ? clampAmount(p, Number(v)) : Number(v);
    }
    total += reachOf(spec.reach, params);
  }
  return Number.isNaN(total) ? Infinity : total;
}

/** How far (shares of the canvas's short side) a layer's active effects read from, its scale included: what its renders are padded by. */
export function layerReach(layer: Layer, catalogue: Record<string, EffectSpec>): number {
  return layer.effects_on ? stackReach(layer.effects, catalogue) * sizeOf(layer.transform) * (layer.effect_scale ?? 1) : 0;
}
