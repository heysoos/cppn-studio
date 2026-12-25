// A reframed canvas: effects go on reading the art that was cropped off it, at the size they had.
import { describe, expect, it } from "vitest";
import { layerReach, resolveParams } from "../effects/space";
import type { Doc, EffectSpec, Layer } from "../protocol";
import { useApp } from "../state/store";
import { lookBox } from "./ownLook";
import { canvasRect, paddedRegion, pictureRegion, readRect } from "./scheduler";

const plain = { canvas: { width_px: 200, height_px: 100, dpi: 300, background: null }, layers: [] } as unknown as Doc;
const cropped = { ...plain, canvas: { ...plain.canvas, reach: [-4, -1, 2, 1] } } as Doc;

describe("a reframed canvas", () => {
  it("lets effects read what was cropped away, and no further", () => {
    expect(readRect(plain)).toEqual(canvasRect(plain));
    const region = { ...canvasRect(cropped), width: 200, height: 100 };
    expect(paddedRegion(region, Infinity, cropped)).toEqual({ x0: -4, y0: -1, x1: 2, y1: 1, width: 300, height: 100 });
    expect(paddedRegion(region, Infinity, plain)).toEqual(region);
    expect(paddedRegion(region, Infinity, cropped, 4096, canvasRect(cropped))).toEqual(region);
  });

  it("draws small pictures with it, and shows only the canvas", () => {
    const region = pictureRegion(cropped, 60, 30);
    expect([region.width, region.height]).toEqual([90, 30]);
    useApp.setState({ doc: cropped });
    expect(lookBox({ pixels: new Uint8ClampedArray(0), width: 90, height: 30, region })).toEqual({ left: 30, top: 0, width: 60, height: 30 });
    useApp.setState({ doc: plain });
    expect(lookBox({ pixels: new Uint8ClampedArray(0), width: 60, height: 30, region: pictureRegion(plain, 60, 30) })).toEqual({ left: 0, top: 0, width: 60, height: 30 });
  });

  it("scales effects by the layer's effect_scale and lays patterns from the origin", () => {
    const spec = { kind: "blur", reach: { param: "radius", factor: 1 }, passes: [], params: [{ name: "radius", kind: "amount", unit: "size", default: 0.1, min: 0, max: 1, choices: [] }] } as unknown as EffectSpec;
    const layer = { effects_on: true, effect_scale: 2, effects: [{ id: "e", kind: "blur", enabled: true, params: {} }], transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 } } as unknown as Layer;
    expect(layerReach(layer, { blur: spec })).toBeCloseTo(0.2);
    const out = resolveParams(spec, {}, { ...canvasRect(plain), width: 200, height: 100 }, layer.transform, 2, [0.5, -0.5]);
    expect(out.p_doc_origin).toEqual([125, 25]);
  });
});
