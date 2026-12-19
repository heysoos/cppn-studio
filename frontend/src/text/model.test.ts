import { describe, expect, it } from "vitest";
import type { Doc, Layer } from "../protocol";
import { applyLocal } from "../state/applyCmd";
import { boxFromDrag, docToText, textExtent, textToDoc, textToScreen } from "./geometry";
import { isText, textName, TEXT_DEFAULTS } from "./model";
import { apply } from "../gl/affine";

const doc = (layers: Layer[] = []): Doc => ({ canvas: { width_px: 400, height_px: 200, dpi: 72, background: null }, layers });

describe("text names", () => {
  it("follow the first line that is not blank, shortened", () => {
    expect(textName("")).toBe("Text");
    expect(textName("\n  \n Hello \nworld")).toBe("Hello");
    expect(textName("x".repeat(40))).toBe("x".repeat(31) + "…");
  });
});

describe("local text commands", () => {
  it("add a text layer with the defaults, on top or above a layer", () => {
    let d = applyLocal(doc(), { op: "add_text", id: "t1", props: { text: "Hi" }, transform: { tx: 0.5, ty: 0.25 } });
    expect(d.layers).toHaveLength(1);
    const t = d.layers[0];
    expect(isText(t) && t.text).toBe("Hi");
    expect(t.name).toBe("Hi");
    expect(isText(t) && t.size).toBe(TEXT_DEFAULTS.size);
    expect(t.transform).toEqual({ tx: 0.5, ty: 0.25, rotation: 0, scale_x: 1, scale_y: 1 });
    d = applyLocal(d, { op: "add_text", id: "t2", props: {} });
    d = applyLocal(d, { op: "add_text", id: "t3", props: {}, above: "t1" });
    expect(d.layers.map((l) => l.id)).toEqual(["t1", "t3", "t2"]);
  });
  it("leave an add without an id to the engine", () => {
    expect(applyLocal(doc(), { op: "add_text", props: {} }).layers).toHaveLength(0);
  });
  it("set text: the name follows until renamed", () => {
    let d = applyLocal(doc(), { op: "add_text", id: "t1", props: { text: "Hi" } });
    d = applyLocal(d, { op: "set_text", id: "t1", props: { text: "Bye", size: 20 } });
    expect(d.layers[0].name).toBe("Bye");
    d = { ...d, layers: [{ ...d.layers[0], named: true, name: "Mine" } as Layer] };
    d = applyLocal(d, { op: "set_text", id: "t1", props: { text: "Again" } });
    expect(d.layers[0].name).toBe("Mine");
  });
});

describe("text geometry", () => {
  const t = { tx: 0.2, ty: -0.1, rotation: Math.PI / 2, scale_x: 2, scale_y: 2 };
  it("text pixels are canvas pixels at scale 1", () => {
    const m = textToDoc({ tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 100);
    expect(apply(m, 100, 50)).toEqual([1, 0.5]);
  });
  it("text to document and back", () => {
    const [x, y] = apply(textToDoc(t, 100), 30, 10);
    const back = apply(docToText(t, 100), x, y);
    expect(back[0]).toBeCloseTo(30, 9);
    expect(back[1]).toBeCloseTo(10, 9);
  });
  it("text to screen follows the view", () => {
    const m = textToScreen({ tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 100, { cx: 0, cy: 0, zoom: 50 }, { width: 200, height: 100 });
    expect(apply(m, 100, 0)).toEqual([150, 50]);
  });
  it("a drag makes a box from its top-left corner, in text pixels", () => {
    const made = boxFromDrag([0.5, 0.2], [-0.5, -0.2], 100);
    expect(made.transform).toEqual({ tx: -0.5, ty: -0.2, rotation: 0, scale_x: 1, scale_y: 1 });
    expect(made.box[0]).toBeCloseTo(100, 9);
    expect(made.box[1]).toBeCloseTo(40, 9);
  });
  it("the extent of a layout, in layer units", () => {
    expect(textExtent([0, -40, 100, 10], 100)).toEqual([0, -0.4, 1, 0.1]);
  });
});
