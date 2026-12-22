import { describe, expect, it } from "vitest";
import { overBackground, parseCss, pixelAt, seenThrough, withinView } from "./eyedropper";

describe("reading a colour off the app's own UI", () => {
  it("reads computed colours, with and without alpha, and says when it cannot", () => {
    expect(parseCss("rgb(255, 0, 51)")).toEqual([1, 0, 0.2, 1]);
    expect(parseCss("rgba(0, 0, 0, 0)")).toEqual([0, 0, 0, 0]);
    expect(parseCss("rgb(0 0 255 / 50%)")).toEqual([0, 0, 1, 0.5]);
    expect(parseCss("color(srgb 1 0 0)")).toBeNull();
  });
  it("looks through clear surfaces to the first solid one", () => {
    expect(seenThrough([[0, 0, 0, 0], [1, 0, 0, 1], [0, 1, 0, 1]])).toBe("#ff0000");
    expect(seenThrough([[1, 1, 1, 0.5], [0, 0, 0, 1]])).toBe("#808080");
  });
  it("invents nothing: a surface it cannot read, or nothing solid, is no colour", () => {
    expect(seenThrough([null, [1, 0, 0, 1]])).toBeNull();
    expect(seenThrough([[1, 0, 0, 0.5], null])).toBeNull();
    expect(seenThrough([[1, 0, 0, 0.5]])).toBeNull();
    expect(seenThrough([[1, 0, 0, 1], null])).toBe("#ff0000"); // what is under a solid surface does not matter
  });
  it("finds the picture's pixel for each way it is fitted in its box", () => {
    const box = { width: 200, height: 100 };
    const pic = { width: 10, height: 10 };
    expect(pixelAt(box, pic, "fill", 199, 99)).toEqual([9, 9]);
    expect(pixelAt(box, pic, "contain", 55, 5)).toEqual([0, 0]);
    expect(pixelAt(box, pic, "contain", 10, 50)).toBeNull(); // the empty strip beside it
    expect(pixelAt(box, pic, "cover", 0, 0)).toEqual([0, 2]);
    expect(pixelAt(box, pic, "none", 100, 50)).toEqual([5, 5]);
  });
});

describe("the canvas's edges", () => {
  it("end what can be read, whatever of the document goes on past them", () => {
    const view = { width: 300, height: 200, dpr: 2 };
    for (const [x, y] of [[0, 0], [599, 399], [300, 200]]) expect(withinView([x, y], view)).toBe(true);
    for (const [x, y] of [[-1, 5], [5, -1], [600, 5], [5, 400]]) expect(withinView([x, y], view)).toBe(false);
  });
});

describe("a pixel of the document", () => {
  it("is seen over the document's background", () => {
    expect(overBackground([255, 0, 0, 255], [1, 1, 1])).toBe("#ff0000");
    expect(overBackground([255, 0, 0, 128], [1, 1, 1])).toBe("#ff7f7f");
    expect(overBackground([0, 0, 0, 0], [1, 1, 1])).toBe("#ffffff");
  });
  it("without a background is its own colour, and none where it is clear", () => {
    expect(overBackground([255, 0, 0, 128], null)).toBe("#ff0000");
    expect(overBackground([0, 0, 0, 0], null)).toBeNull();
  });
});
