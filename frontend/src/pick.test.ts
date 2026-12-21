// The Move tool's auto-select: a click picks the topmost shown layer with something under the pointer.
import { describe, expect, it } from "vitest";
import type { Doc, Layer } from "./protocol";
import { cppn, doc } from "./testDocs";
import { clickPick, layerUnder, type Probe } from "./pick";

/** Alpha for a doc holding one layer, by the layers in it: `at` right under the pointer, `near` the most within a few screen pixels. */
const alphaBy = (alpha: Record<string, number>) => (one: Doc) => Math.min(...one.layers.map((l) => alpha[l.id] ?? 0));
const probe = (at: Record<string, number>, near: Record<string, number> = at, inBox: Record<string, boolean | null> = {}): Probe => ({
  at: alphaBy(at),
  near: alphaBy(near),
  inBox: (layer) => inBox[layer.id] ?? null,
});
const text = (id: string): Layer => ({ ...cppn(id), kind: "text" }) as unknown as Layer;
const pixels = (id: string): Layer => ({ ...cppn(id), kind: "pixels", asset: "a1" }) as unknown as Layer;

describe("the layer under the pointer", () => {
  it("is the topmost one with pixels there (the last in the list is on top)", () => {
    const d = doc(cppn("a"), cppn("b"), cppn("c"));
    expect(layerUnder(d, probe({ a: 1, b: 1, c: 0 }))).toBe("b");
    expect(layerUnder(d, probe({ a: 1, b: 0, c: 0 }))).toBe("a");
    expect(layerUnder(d, probe({}))).toBeNull();
  });

  it("skips hidden layers and almost-clear pixels", () => {
    const d = doc(cppn("a"), cppn("b", { visible: false }), cppn("c"));
    expect(layerUnder(d, probe({ a: 1, b: 1, c: 0.01 }))).toBe("a");
  });

  it("a text layer is hit anywhere in its text box: between letters too, not just outside it", () => {
    const d = doc(cppn("a"), text("t"));
    expect(layerUnder(d, probe({ a: 1, t: 0 }, { a: 1, t: 0 }, { t: true }))).toBe("t");
    expect(layerUnder(d, probe({ a: 1, t: 0 }, { a: 1, t: 0.4 }, { t: false }))).toBe("a");
    // its box not known yet (the font still loading): its pixels decide
    expect(layerUnder(d, probe({ a: 1, t: 0 }, { a: 1, t: 0.4 }))).toBe("t");
  });

  it("a pixel or image layer is hit on its pixels or a few screen pixels from them", () => {
    const d = doc(cppn("a"), pixels("p"));
    expect(layerUnder(d, probe({ a: 1, p: 0 }, { a: 1, p: 0.6 }))).toBe("p");
    expect(layerUnder(d, probe({ a: 1, p: 0 }, { a: 1, p: 0.02 }))).toBe("a");
  });

  it("a network or fill layer is picked only when no other layer is there, even above them", () => {
    const d = doc(pixels("p"), text("t"), cppn("a"), cppn("b", { kind: "fill" } as any));
    expect(layerUnder(d, probe({ a: 1, b: 1, p: 1 }))).toBe("p");
    expect(layerUnder(d, probe({ a: 1, b: 1 }, { a: 1, b: 1 }, { t: true }))).toBe("t");
    expect(layerUnder(d, probe({ a: 1, b: 1 }))).toBe("b");
    expect(layerUnder(d, probe({ a: 1, b: 0 }, { a: 1, b: 0.5 }))).toBe("a"); // a network is read right under the pointer
  });

  it("reads each layer by itself; a clipped one counts only where the layer it clips to has pixels", () => {
    const d = doc(cppn("a"), cppn("b", { clip: true }));
    const seen: string[][] = [];
    const alpha = (want: Record<string, number>): Probe => {
      const read = (one: Doc) => {
        seen.push(one.layers.map((l) => l.id));
        expect(one.layers[0]).toMatchObject({ clip: false, visible: true });
        return alphaBy(want)(one);
      };
      return { at: read, near: read, inBox: () => null };
    };
    expect(layerUnder(d, alpha({ a: 0, b: 1 }))).toBeNull(); // b shows only where a does
    expect(layerUnder(d, alpha({ a: 1, b: 1 }))).toBe("b");
    expect(layerUnder(d, alpha({ a: 1, b: 0 }))).toBe("a");
    expect(seen.every((one) => one.length === 1)).toBe(true);
    // a text clipped to a network: in its box and where the network shows
    const t = doc(cppn("a"), { ...text("t"), clip: true } as Layer);
    expect(layerUnder(t, probe({ a: 1 }, { a: 1 }, { t: true }))).toBe("t");
    expect(layerUnder(t, probe({ a: 0 }, { a: 0 }, { t: true }))).toBeNull();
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
