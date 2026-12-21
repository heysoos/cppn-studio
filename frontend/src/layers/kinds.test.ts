import { describe, expect, it } from "vitest";
import type { Layer } from "../protocol";
import { brushOnPick, brushTarget, hasPixels, layerKind, strokeWhere } from "./kinds";

const base = { id: "a", name: "a", visible: true, opacity: 1, blend: "normal", mask: null } as unknown as Layer;
const cppn = { ...base, kind: "cppn" } as Layer;
const imported = { ...base, kind: "image", asset: "x" } as Layer;
const pixels = { ...base, kind: "pixels", asset: "x" } as Layer;

describe("layer kinds", () => {
  it("only a pixel layer has pixels to paint; CPPN layers and imported images are live", () => {
    expect([cppn, imported, pixels].map(hasPixels)).toEqual([false, false, true]);
  });
  it("the brush paints pixels only on a pixel layer; asking for pixels on a live layer is locked", () => {
    expect(brushTarget(pixels, "layer")).toBe("layer");
    expect(brushTarget(pixels, "mask")).toBe("mask");
    expect(brushTarget(cppn, "mask")).toBe("mask");
    expect(brushTarget(cppn, "layer")).toBe("locked");
    expect(brushTarget(imported, "layer")).toBe("locked");
  });
  it("picking the brush keeps painting pixels: a live layer gets a layer above, not its mask", () => {
    expect(brushOnPick(cppn, "layer")).toBe("layer");
    expect(brushOnPick(pixels, "mask")).toBe("mask");
  });
  it("a brush or fill stroke on a live layer paints a new layer above it; the eraser has nothing to erase there", () => {
    expect(strokeWhere(cppn, "layer", "brush")).toBe("above");
    expect(strokeWhere(imported, "layer", "fill")).toBe("above");
    expect(strokeWhere(cppn, "layer", "eraser")).toBe("locked");
    expect(strokeWhere(cppn, "mask", "eraser")).toBe("here");
    expect(strokeWhere(pixels, "layer", "brush")).toBe("here");
  });
});

describe("layerKind", () => {
  it("is what the layer is, whether or not it is a training target", () => {
    const text = { ...base, kind: "text" } as Layer;
    for (const [layer, kind] of [[cppn, "cppn"], [imported, "image"], [pixels, "pixels"], [text, "text"]] as const) {
      expect(layerKind({ ...layer, target: false } as Layer)).toBe(kind);
      expect(layerKind({ ...layer, target: true } as Layer)).toBe(kind);
    }
  });
});
