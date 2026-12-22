// Text and tools: another tool ends the edit (the bar, the highlight and the box go with it), and
// editing text from the Move tool picks the Type tool, so nothing depends on the tool before.
import { beforeEach, describe, expect, it } from "vitest";
import type { TextLayer } from "../protocol";
import { setSender, useApp } from "../state/store";
import { TEXT_DEFAULTS } from "./model";
import { commitText, editText, typeInto, useTextEdit } from "./session";

const text = (id: string): TextLayer =>
  ({ ...TEXT_DEFAULTS, id, name: id, named: false, kind: "text", visible: true, opacity: 1, blend: "normal", mask: null, target: false, clip: false, effects: [], transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, text: "Hi" }) as unknown as TextLayer;

beforeEach(() => {
  setSender(() => {});
  useTextEdit.setState({ editing: null });
  useApp.setState({ doc: { canvas: { width_px: 800, height_px: 600, dpi: 72, background: null }, layers: [text("a")] }, lastSeq: 0, selectedId: "a", selectedIds: ["a"], tool: "move", transforming: false, transformEdit: null });
});

describe("switching tools while typing", () => {
  it("any other tool, the Move tool included, ends the edit", () => {
    for (const tool of ["move", "brush", "eraser", "marquee", "fill", "eyedropper", "hand"] as const) {
      useApp.setState({ tool: "text" });
      editText(useApp.getState().doc!.layers[0] as TextLayer);
      expect(useTextEdit.getState().editing).not.toBeNull();
      useApp.getState().setTool(tool);
      expect(useTextEdit.getState().editing).toBeNull();
    }
  });

  it("picking the Type tool again keeps the edit", () => {
    useApp.setState({ tool: "text" });
    editText(useApp.getState().doc!.layers[0] as TextLayer);
    useApp.getState().setTool("text");
    expect(useTextEdit.getState().editing?.id).toBe("a");
  });
});

describe("editing text from the Move tool", () => {
  it("picks the Type tool, so the edit ending (undo, redo) leaves the Type tool and its bar", () => {
    typeInto(useApp.getState().doc!.layers[0] as TextLayer);
    expect(useApp.getState().tool).toBe("text");
    expect(useTextEdit.getState().editing?.id).toBe("a");
    commitText(); // what Ctrl+Z does first while typing
    expect(useApp.getState().tool).toBe("text");
  });
});
