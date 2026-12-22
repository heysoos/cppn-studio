import { describe, expect, it } from "vitest";
import { localAffine } from "../gl/affine";
import { cppn, doc, T0 } from "../testDocs";
import type { FrameHeader, Transform } from "../protocol";
import { arrivedUnder, noteEngineDoc, placementOf } from "./placements";

const T = (t: Partial<Transform>): Transform => ({ ...T0, ...t });
const header = (t: Transform | null, kind = "layer"): FrameHeader => ({ kind, layer: "a", req: 1, width: 1, height: 1, final: true, ...(t && { toLocal: localAffine(t) }) }) as FrameHeader;
const engineHas = (transform: Transform) => noteEngineDoc(doc(cppn("a", { transform })));

describe("the placement a picture was drawn under", () => {
  it.each([T({ scale_x: -1 }), T({ scale_x: -1, scale_y: -1 }), T({ rotation: Math.PI }), T({ rotation: 7, tx: 0.2, scale_x: -1.3, scale_y: 0.01 })])("is the engine's own, not a reading of its affine: %o", (t) => {
    engineHas(t);
    expect(arrivedUnder(header(t))).toEqual(t);
    expect(arrivedUnder(header(t, "thumb"))).toEqual(t);
    expect(arrivedUnder(header(null, "variation"))).toEqual(t);
  });

  it("is not said of a mask's picture, which is placed by the mask", () => {
    engineHas(T({ scale_x: -1 }));
    expect(arrivedUnder(header(T({}), "mask"))).toBeUndefined();
  });

  it("is read from the affine when the state does not have it, flipped the way the layer is known to be", () => {
    const got = placementOf(localAffine(T({ rotation: 0.3, scale_x: -2, scale_y: 0.5, tx: 0.4 })), T({ scale_x: -1 }));
    expect(Math.cos(got.rotation)).toBeCloseTo(Math.cos(0.3), 9);
    expect(Math.sin(got.rotation)).toBeCloseTo(Math.sin(0.3), 9);
    expect([got.scale_x, got.scale_y, got.tx].map((v) => +v.toFixed(9))).toEqual([-2, 0.5, 0.4]);
    expect(placementOf(localAffine(T({ scale_x: 2, scale_y: 2 }))).scale_x).toBeCloseTo(2, 9);
  });
});
