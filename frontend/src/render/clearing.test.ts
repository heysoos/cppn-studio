import { describe, expect, it } from "vitest";
import { clearedOn } from "./clearing";
import type { Layer } from "../protocol";

const layer = (over: Partial<Layer>): Layer => ({ id: "a", kind: "cppn", ...over }) as Layer;

describe("what a Delete in a selection shows at once", () => {
  it("clears a paint layer's own pixels", () => {
    expect(clearedOn(layer({ kind: "image", paint: true } as Partial<Layer>), "layer")).toBe("layer");
  });
  it("hides through the mask, also on a live layer that has no mask yet (the engine makes one)", () => {
    expect(clearedOn(layer({ kind: "image", paint: true } as Partial<Layer>), "mask")).toBe("mask");
    expect(clearedOn(layer({ kind: "cppn", mask: null } as Partial<Layer>), "mask")).toBe("mask");
    expect(clearedOn(layer({ kind: "cppn" }), "layer")).toBe("mask");
  });
});
