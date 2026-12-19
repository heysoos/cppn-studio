import { describe, expect, it } from "vitest";
import cases from "../../../tests/fixtures/effect_space.json";
import type { EffectParam, EffectSpec } from "../protocol";
import { CURVE_LUT_SIZE } from "../gl/curves";
import { resolveParams, shortSide, type Lut } from "./space";

const param = (p: Partial<EffectParam> & Pick<EffectParam, "name" | "kind">): EffectParam => ({
  label: "", help: "", default: 0, min: null, max: null, choices: [], unit: null, ...p,
});
const spec = (params: EffectParam[]): EffectSpec => ({
  kind: "t", label: "T", group: "Blur", help: "", training: "exact", training_note: "", local: false,
  picture: "split", reach: 0 as never, params, passes: [], icon: "", example: false,
});

describe("resolveParams matches the engine's Space", () => {
  it.each(cases.map((c, i) => [i, c] as const))("fixture case %i", (_i, c) => {
    const s = spec([
      param({ name: "size", kind: "amount", unit: "size", min: 0, max: 10 }),
      param({ name: "angle", kind: "amount", unit: "angle", min: -10, max: 10 }),
      param({ name: "at", kind: "point", unit: "point", default: [0, 0] }),
    ]);
    const out = resolveParams(s, { size: c.size, angle: c.angle, at: c.point }, c.region, c.transform, "short" in c ? (c.short as number) : 2);
    expect(out.p_size as number).toBeCloseTo(c.expect.px, 6);
    expect(out.p_angle as number).toBeCloseTo(c.expect.angle_px, 9);
    const at = out.p_at as number[];
    expect(at[0]).toBeCloseTo(c.expect.point_px[0], 6);
    expect(at[1]).toBeCloseTo(c.expect.point_px[1], 6);
  });

  it("has a portrait case, whose short side is its width", () => {
    expect(cases.some((c) => "short" in c && (c.short ?? 2) < 2)).toBe(true);
  });

  it("shortSide is the height unless the canvas is portrait", () => {
    expect(shortSide({ width_px: 300, height_px: 200 })).toBe(2);
    expect(shortSide({ width_px: 200, height_px: 400 })).toBe(1);
  });

  it("gives the document's origin in the region's pixels, as the engine does", () => {
    const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 96, height: 64 };
    const out = resolveParams(spec([]), {}, region, { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 2);
    expect(out.p_doc_origin).toEqual([48, 32]);
    const panned = resolveParams(spec([]), {}, { ...region, x0: -1.5 + 7 / 32, width: 89 }, { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 2);
    expect(panned.p_doc_origin).toEqual([41, 32]);
  });

  it("snaps a stepped amount to its step", () => {
    const s = spec([param({ name: "n", kind: "amount", default: 1, min: 1, max: 12, step: 1 })]);
    const c = cases[0];
    expect(resolveParams(s, { n: 3.4 }, c.region, c.transform, 2).p_n).toBe(3);
    expect(resolveParams(s, { n: 99 }, c.region, c.transform, 2).p_n).toBe(12);
  });

  it("fills defaults, clamps, and converts choices, flags and colours", () => {
    const s = spec([
      param({ name: "n", kind: "amount", default: 0.5, min: 0, max: 1 }),
      param({ name: "mode", kind: "choice", default: "a", choices: ["a", "b"] }),
      param({ name: "on", kind: "flag", default: false }),
      param({ name: "col", kind: "colour", default: "#ff8000" }),
    ]);
    const c = cases[0];
    const out = resolveParams(s, { n: 7, mode: "b", on: true }, c.region, c.transform, 2);
    expect(out.p_n).toBe(1);
    expect(out.p_mode).toBe(1);
    expect(out.p_on).toBe(1);
    expect(out.p_col as number[]).toEqual([1, 128 / 255, 0]);
    expect(resolveParams(s, { mode: "zzz" }, c.region, c.transform, 2).p_mode).toBe(0);
  });
});

describe("a curves setting", () => {
  const T = 1 / 3;
  const lift = [[0, 0, T, T, 1, 1], [0.5, 0.75, T, T, 0, 0], [1, 1, T, T, 1, 1]];
  const s = spec([param({ name: "curves", kind: "curves", default: {} as never })]);
  const region = { x0: -1, y0: -1, x1: 1, y1: 1, width: 4, height: 4 };
  const plain = { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 };

  it("becomes a lookup table and each channel's tone, as tone_curve/effect.glsl reads them", () => {
    const curves = { all: { exposure: 1, contrast: 0.3, points: lift }, r: { exposure: -1 }, g: { contrast: 0.5, levels: [0, 1, 0.5, 0, 1] }, a: { points: lift } };
    const out = resolveParams(s, { curves: curves as never }, region, plain, 2);
    const lut = out.p_curves as Lut;
    expect([lut.width, lut.height]).toEqual([CURVE_LUT_SIZE, 2]);
    expect(lut.data.length).toBe(CURVE_LUT_SIZE * 2 * 4);
    const mid = (CURVE_LUT_SIZE - 1) / 2;
    expect(lut.data[(CURVE_LUT_SIZE + mid) * 4]).toBeCloseTo(0.75, 3); // row 1: the All curve, in red
    expect(lut.data[mid * 4 + 3]).toBeCloseTo(0.75, 3); // row 0: alpha's curve in alpha
    expect(lut.data[mid * 4 + 1]).toBeCloseTo(1, 3); // green's levels: 0.5 is already white
    expect(lut.data[mid * 4 + 2]).toBeCloseTo(0.5, 3); // blue has no curve: straight
    expect(out.p_curves_all).toEqual([2, 0.3]);
    expect(out.p_curves_all_on).toBe(1);
    expect(out.p_curves_exposure).toEqual([0.5, 1, 1, 1]);
    expect(out.p_curves_contrast).toEqual([0, 0.5, 0, 0]);
    expect(out.p_curves_on).toEqual([0, 1, 0, 1]);
  });

  it("is the same table for the same curves, and none is a straight line", () => {
    const a = resolveParams(s, { curves: { r: { points: lift } } as never }, region, plain, 2).p_curves as Lut;
    const b = resolveParams(s, { curves: { r: { points: lift } } as never }, region, plain, 2).p_curves as Lut;
    expect(a.key).toBe(b.key);
    const none = resolveParams(s, {}, region, plain, 2);
    expect(none.p_curves_all).toEqual([1, 0]);
    expect(none.p_curves_all_on).toBe(0);
    expect(none.p_curves_on).toEqual([0, 0, 0, 0]);
  });
});
