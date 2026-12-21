// Which text layers a click with the Type tool (or a double-click with the Move tool) can land in:
// the ones the canvas shows, topmost first. Being a training target changes what view shows a
// layer, never whether it is text.
import { describe, expect, it } from "vitest";
import type { Doc, Layer, TextLayer } from "../protocol";
import { TEXT_DEFAULTS } from "./model";
import { clickableText } from "./hitTest";

const text = (id: string, extra: Partial<TextLayer> = {}): Layer =>
  ({ ...TEXT_DEFAULTS, id, name: id, kind: "text", visible: true, opacity: 1, blend: "normal", mask: null, target: false, clip: false, effects: [], transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, text: "Hi", ...extra }) as unknown as Layer;
const cppn = (id: string, extra: Partial<Layer> = {}): Layer => ({ id, name: id, kind: "cppn", visible: true, opacity: 1, blend: "normal", mask: null, target: false, clip: false, effects: [], ...extra }) as unknown as Layer;
const doc = (...layers: Layer[]): Doc => ({ canvas: { width_px: 800, height_px: 600, dpi: 72, background: null }, layers }) as unknown as Doc;
const ids = (d: Doc, view: "picture" | "target" | "both", solo: string[] = []) => clickableText(d, view, solo).map((l) => l.id);

describe("text a click can land in", () => {
  it("is every shown text layer, topmost first, whatever is above or below it", () => {
    expect(ids(doc(cppn("c"), text("a"), text("b")), "both")).toEqual(["b", "a"]);
    expect(ids(doc(text("a"), cppn("c")), "both")).toEqual(["a"]);
  });

  it("includes a text layer that is a training target, wherever the canvas shows it", () => {
    const d = doc(cppn("c"), text("t", { target: true }));
    expect(ids(d, "both")).toEqual(["t"]);
    expect(ids(d, "target")).toEqual(["t"]);
    // the artwork alone does not show the target: a click there is not on it
    expect(ids(d, "picture")).toEqual([]);
  });

  it("leaves out hidden layers, and in the targets view the artwork", () => {
    expect(ids(doc(text("a", { visible: false })), "both")).toEqual([]);
    expect(ids(doc(text("a"), text("t", { target: true })), "target")).toEqual(["t"]);
  });

  it("follows solo", () => {
    expect(ids(doc(text("a"), text("b")), "both", ["a"])).toEqual(["a"]);
  });
});
