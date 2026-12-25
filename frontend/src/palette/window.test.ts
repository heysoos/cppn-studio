import { describe, expect, it } from "vitest";
import type { Doc } from "../protocol";
import { imageSources, outputChannels, outputRestarts, wheelHue } from "./window";

describe("palette window helpers", () => {
  it("names each output of the network, alpha last", () => {
    expect(outputChannels("rgb", false).map((c) => c.letter)).toEqual(["R", "G", "B"]);
    expect(outputChannels("hsv", true).map((c) => c.letter)).toEqual(["H", "S", "V", "α"]);
    expect(outputChannels("oklab", false).map((c) => c.letter)).toEqual(["L", "a", "b"]);
    expect(outputChannels("evenlab", false).map((c) => c.letter)).toEqual(["L", "a", "b"]);
    expect(outputChannels("mono", true).map((c) => c.letter)).toEqual(["t", "α"]);
  });

  it("reads the hue off the wheel: 0 to the right, clockwise on screen", () => {
    expect(wheelHue(10, 0, 0, 0)).toBeCloseTo(0);
    expect(wheelHue(0, 10, 0, 0)).toBeCloseTo(90);
    expect(wheelHue(-10, 0, 0, 0)).toBeCloseTo(180);
    expect(wheelHue(0, -10, 0, 0)).toBeCloseTo(270);
  });

  it("offers the target images and image layers to pick colours from, each once", () => {
    const obj = (asset: string | null) => ({ kind: "image", source: "image", asset });
    const doc = {
      canvas: {},
      layers: [
        { id: "a", kind: "cppn", name: "Net", train: { objectives: [obj("t1"), obj(null), obj("t1")] } },
        { id: "b", kind: "image", name: "Photo", asset: "p1" },
        { id: "c", kind: "image", name: "Same", asset: "t1" },
        { id: "d", kind: "cppn", name: "Other", train: null },
      ],
    } as unknown as Doc;
    expect(imageSources(doc, "a")).toEqual([
      { asset: "t1", label: "Target" },
      { asset: "p1", label: "Photo" },
    ]);
    expect(imageSources(doc, "d")).toEqual([
      { asset: "p1", label: "Photo" },
      { asset: "t1", label: "Same" },
    ]);
  });
});

describe("output mode", () => {
  it("only a change to or from Palette rebuilds the network", () => {
    expect(outputRestarts("rgb", "hsv")).toBe(false);
    expect(outputRestarts("oklab", "rgb")).toBe(false);
    expect(outputRestarts("rgb", "mono")).toBe(true);
    expect(outputRestarts("mono", "oklab")).toBe(true);
    expect(outputRestarts("mono", "mono")).toBe(false);
  });
});
