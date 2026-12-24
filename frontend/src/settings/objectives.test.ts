import { describe, expect, it } from "vitest";
import type { Objective } from "../protocol";
import { aimsAtFile, asksForSomething, mixAmount, mixLine, mixOf, readsEdges } from "./objectives";

describe("an image goal's mix", () => {
  const image = (o: Partial<Objective>) => ({ kind: "image", source: "image", enabled: true, weight: 1, channels: "", ...o }) as Objective;
  it("is pixels alone where the engine leaves it out, and its fold says nothing", () => {
    expect(mixOf(image({}))).toEqual({ mix_pixels: 1, mix_gradient: 0, mix_laplacian: 0, mix_size: 0.005 });
    expect(mixLine(image({}))).toBe("");
    expect(mixLine(image({ mix_size: 0.02 }))).toBe(""); // changes nothing by itself
    expect(readsEdges(image({}))).toBe(false);
  });
  it("names what counts", () => {
    expect(mixLine(image({ mix_gradient: 0.5 }))).toBe("1 · 0.5 · 0");
    expect(mixLine(image({ mix_pixels: 0, mix_gradient: 1, mix_laplacian: 0.254 }))).toBe("0 · 1 · 0.25");
    expect(mixLine(image({ mix_gradient: 0.5, mix_laplacian: 0.25 }))).toBe("1 · 0.5 · 0.25");
    expect(mixLine(image({ mix_pixels: 0, mix_gradient: 1 }))).toBe("Gradient 1");
    expect(mixLine(image({ mix_pixels: 0 }))).toBe("Off");
    expect(readsEdges(image({ mix_laplacian: 0.1 }))).toBe(true);
  });
  it("keeps what a slider shows: one that reads 0 is 0", () => {
    expect([0.004, 0.006, 0.9616].map(mixAmount)).toEqual([0, 0.01, 0.96]);
  });
  it("at 0 throughout asks for nothing, unless transparency is trained", () => {
    expect(asksForSomething(image({ mix_pixels: 0 }), false)).toBe(false);
    expect(asksForSomething(image({ mix_pixels: 0 }), true)).toBe(true);
    expect(asksForSomething(image({ mix_pixels: 0, channels: "rgb" }), true)).toBe(false);
    expect(asksForSomething(image({ mix_pixels: 0, mix_gradient: 1 }), false)).toBe(true);
    expect(asksForSomething(image({ weight: 0 }), false)).toBe(false);
  });
});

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
