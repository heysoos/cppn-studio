// The page draws a text layer whose type changed, from the moment the document changes, so the
// engine's old picture is never shown under the new settings (a scale baked into the size).
import { describe, expect, it } from "vitest";
import type { Doc, TextLayer } from "../protocol";
import { TEXT_DEFAULTS } from "./model";
import { typeChanged } from "./preview";

const text = (id: string, extra: Partial<TextLayer> = {}): TextLayer =>
  ({ ...TEXT_DEFAULTS, id, name: id, named: false, kind: "text", visible: true, opacity: 1, blend: "normal", mask: null, target: false, clip: false, effects: [], transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, text: "Hi", ...extra }) as TextLayer;
const doc = (...layers: TextLayer[]): Doc => ({ canvas: { width_px: 800, height_px: 600, dpi: 72, background: null }, layers }) as unknown as Doc;

describe("the text layers whose type changed", () => {
  it("are those whose size, box, words or look changed, as a baked scale or its undo does", () => {
    const before = doc(text("a", { transform: { tx: 0, ty: 0, rotation: 0, scale_x: 2, scale_y: 2 } }), text("b"));
    const baked = doc(text("a", { size: 96 }), text("b"));
    expect(typeChanged(before, baked)).toEqual(["a"]);
    expect(typeChanged(baked, before)).toEqual(["a"]);
  });
  it("are not those only moved, hidden, renamed or faded: the engine's picture follows those", () => {
    const before = doc(text("a"), text("b"));
    const after = doc(text("a", { transform: { tx: 0.3, ty: 0, rotation: 0.2, scale_x: 2, scale_y: 1 }, opacity: 0.5, name: "x" }), text("b", { visible: false }));
    expect(typeChanged(before, after)).toEqual([]);
    expect(typeChanged(null, after)).toEqual([]);
  });
});
