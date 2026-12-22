import { describe, expect, it } from "vitest";
import type { Objective } from "../protocol";
import { aimsAtFile } from "./objectives";

const goal = (o: Partial<Objective>) => ({ kind: "image", source: "image", spectrum: "image", asset: "a", ...o }) as Objective;

describe("a goal card's picture of what it aims at", () => {
  it("is the file, as placed on the canvas, for a goal aimed at one", () => {
    for (const kind of ["image", "spectral", "style"] as const) expect(aimsAtFile(goal({ kind })), kind).toBe(true);
  });
  it("is drawn by the engine for other layers, the original, a falloff and an anchor", () => {
    for (const source of ["layers", "layer", "original", "vignette"] as const) expect(aimsAtFile(goal({ source })), source).toBe(false);
    expect(aimsAtFile(goal({ kind: "spectral", spectrum: "slope" }))).toBe(false); // keeps its file for switching back
    expect(aimsAtFile(goal({ kind: "anchor" }))).toBe(false);
    expect(aimsAtFile(goal({ asset: null }))).toBe(false);
  });
});
