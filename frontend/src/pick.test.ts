// The Move tool's auto-select: a click picks the topmost shown layer with something under the pointer.
import { describe, expect, it } from "vitest";
import type { Doc } from "./protocol";
import { cppn, doc } from "./testDocs";
import { clickPick, layerUnder } from "./pick";

/** Alpha under the pointer for a doc holding one layer (or a clip group), by the layers in it. */
const alphaBy = (alpha: Record<string, number>) => (one: Doc) => Math.min(...one.layers.map((l) => alpha[l.id] ?? 0));

describe("the layer under the pointer", () => {
  it("is the topmost one with pixels there (the last in the list is on top)", () => {
    const d = doc(cppn("a"), cppn("b"), cppn("c"));
    expect(layerUnder(d, alphaBy({ a: 1, b: 1, c: 0 }))).toBe("b");
    expect(layerUnder(d, alphaBy({ a: 1, b: 0, c: 0 }))).toBe("a");
    expect(layerUnder(d, alphaBy({}))).toBeNull();
  });

  it("skips hidden layers and almost-clear pixels", () => {
    const d = doc(cppn("a"), cppn("b", { visible: false }), cppn("c"));
    expect(layerUnder(d, alphaBy({ a: 1, b: 1, c: 0.01 }))).toBe("a");
  });

  it("reads each layer by itself; a clipped one counts only where the layer it clips to has pixels", () => {
    const d = doc(cppn("a"), cppn("b", { clip: true }));
    const seen: string[][] = [];
    const alpha = (want: Record<string, number>) => (one: Doc) => {
      seen.push(one.layers.map((l) => l.id));
      expect(one.layers[0]).toMatchObject({ clip: false, visible: true });
      return alphaBy(want)(one);
    };
    expect(layerUnder(d, alpha({ a: 0, b: 1 }))).toBeNull(); // b shows only where a does
    expect(layerUnder(d, alpha({ a: 1, b: 1 }))).toBe("b");
    expect(layerUnder(d, alpha({ a: 1, b: 0 }))).toBe("a");
    expect(seen.every((one) => one.length === 1)).toBe(true);
  });
});

describe("what a click with the Move tool selects", () => {
  it("the layer under it, alone", () => {
    expect(clickPick(["a"], "b", false)).toEqual({ id: "b", mode: "only" });
  });
  it("nothing new when the layer is already selected: the selection moves together", () => {
    expect(clickPick(["a", "b"], "a", false)).toBeNull();
  });
  it("Shift adds the layer", () => {
    expect(clickPick(["a"], "b", true)).toEqual({ id: "b", mode: "toggle" });
  });
  it("nothing under it keeps the selection", () => {
    expect(clickPick(["a"], null, false)).toBeNull();
  });
});
