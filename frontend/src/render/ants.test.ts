import { describe, expect, it } from "vitest";
import { antsShade, carried, insideGrid, selectionEdges } from "./ants";
import type { Selection } from "../state/selection";

// a 20 x 20 grid of pixels, one document unit each, with pixel (x, y) centred on (x + 0.5, y + 0.5)
const W = 20;
const toDoc = (x: number, y: number): [number, number] => [x, y];
const edgesOf = (sel: Selection) => {
  const at = new Set(Array.from(selectionEdges(insideGrid(sel, W, W, toDoc), W, W)));
  return (x: number, y: number) => at.has(y * W + x);
};

describe("the selection's outline", () => {
  it("is the edge of what is selected: a subtracted box draws no line outside the selection", () => {
    // a box with a bite out of its right side: the bite's far half lies outside the box
    const sel: Selection = { shape: "rect", box: [2, 2, 12, 12], more: [{ shape: "rect", box: [8, 5, 16, 9], op: "subtract" }] };
    const edge = edgesOf(sel);
    expect(edge(2, 6)).toBe(true); // the box's left side
    expect(edge(7, 6)).toBe(true); // the bite's inner wall
    expect(edge(14, 6)).toBe(false); // the bite's far side, outside everything: no line
    expect(edge(14, 5)).toBe(false);
    expect(edge(5, 6)).toBe(false); // inside the selection
  });

  it("an added box joins: no line where two shapes overlap", () => {
    const sel: Selection = { shape: "rect", box: [2, 2, 10, 10], more: [{ shape: "ellipse", box: [6, 4, 18, 8], op: "add" }] };
    const edge = edgesOf(sel);
    expect(edge(9, 6)).toBe(false); // the first box's right side runs through the ellipse
    expect(edge(2, 6)).toBe(true);
    expect(edge(17, 6)).toBe(true); // the ellipse's far end
  });

  it("an inverted selection is outlined at the hole", () => {
    const edge = edgesOf({ shape: "rect", box: [5, 5, 15, 15], invert: true });
    expect(edge(4, 10)).toBe(true);
    expect(edge(10, 10)).toBe(false);
    expect(edge(0, 0)).toBe(false); // the grid's border is not an edge
  });

  it("goes along with a view that moves", () => {
    const from = { width: 200, height: 100, key: "", cx: 0, cy: 0, zoom: 50 };
    const to = { width: 300, height: 100, key: "", cx: 0.5, cy: -0.25, zoom: 100 };
    const { k, x, y } = carried(from, to);
    const on = (v: typeof from, dx: number, dy: number) => [v.width / 2 + (dx - v.cx) * v.zoom, v.height / 2 + (dy - v.cy) * v.zoom];
    const [sx, sy] = on(from, 0.7, 0.3);
    expect([sx * k + x, sy * k + y].map((v) => +v.toFixed(6))).toEqual(on(to, 0.7, 0.3).map((v) => +v.toFixed(6)));
  });

  it("marches: the dashes alternate along a line and move with the phase", () => {
    const row = (phase: number) => Array.from({ length: 8 }, (_, x) => antsShade(x, 0, phase));
    expect(row(0)).toEqual([0, 0, 0, 0, 1, 1, 1, 1]);
    expect(row(1)).toEqual([1, 0, 0, 0, 0, 1, 1, 1]);
  });
});
