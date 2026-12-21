import { describe, expect, it } from "vitest";
import type { Objective } from "../protocol";
import { aimsAtLayers } from "./objectives";

const goal = (o: Partial<Objective>) => ({ kind: "image", source: "image", spectrum: "image", ...o }) as Objective;

describe("a goal card's picture of what it aims at", () => {
  it("is the target layers' picture for a Colour, Detail or Style goal aimed at other layers", () => {
    for (const kind of ["image", "spectral", "style"] as const) {
      expect(aimsAtLayers(goal({ kind, source: "layers" })), kind).toBe(true);
      expect(aimsAtLayers(goal({ kind, source: "layer" })), kind).toBe(true);
    }
  });
  it("is not for a goal aimed at a file, the original, or a slope", () => {
    expect(aimsAtLayers(goal({ source: "image" }))).toBe(false);
    expect(aimsAtLayers(goal({ kind: "spectral", source: "original" }))).toBe(false);
    expect(aimsAtLayers(goal({ kind: "spectral", source: "layers", spectrum: "slope" }))).toBe(false);
    expect(aimsAtLayers(goal({ kind: "anchor", source: "layers" }))).toBe(false);
  });
});
