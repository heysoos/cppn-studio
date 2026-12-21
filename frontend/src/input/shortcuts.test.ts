// The tool keys: V is the one Move tool (Ctrl+T turns and scales), Enter and Esc never change the
// tool, D gives the default colour pair back.
import { beforeEach, describe, expect, it } from "vitest";
import { DEFAULT_BRUSH, DEFAULT_COLOURS_KEY } from "../state/brush";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";
import { TOOLS } from "../components/tools";
import { onShortcut } from "./shortcuts";

/** A keydown as the shortcut handler reads it (the tests run without a DOM). */
function press(k: string, extra: Partial<KeyboardEvent> = {}): KeyboardEvent & { defaultPrevented: boolean } {
  const event = { key: k, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, ...extra } as any;
  event.preventDefault = () => (event.defaultPrevented = true);
  return event;
}

beforeEach(() => {
  setSender(() => {});
  useApp.setState({ doc: null, lastSeq: 0, selectedId: null, selectedIds: [], tool: "move", transforming: false, transformEdit: null, selection: null, brush: { ...DEFAULT_BRUSH } });
  useApp.getState().receive(stateMsg(doc(cppn("a"), cppn("b"))));
});

describe("the Move tool", () => {
  it("is V, the first tool on the bar; there are no Rotate or Scale tools", () => {
    expect(TOOLS[0].tool).toBe("move");
    expect(TOOLS[0].name).toBe("Move");
    expect(TOOLS[0].keys).toMatch(/^`V`/);
    expect(TOOLS.map((t) => t.tool)).not.toContain("rotate");
    expect(TOOLS.map((t) => t.tool)).not.toContain("scale");
    useApp.getState().setTool("brush");
    onShortcut(press("v"));
    expect(useApp.getState().tool).toBe("move");
  });

  it("R and S pick no tool", () => {
    useApp.getState().setTool("brush");
    onShortcut(press("r"));
    onShortcut(press("s"));
    expect(useApp.getState().tool).toBe("brush");
  });

  it("Ctrl+T from it shows the box, and Enter leaves the box with the Move tool still picked", () => {
    onShortcut(press("t", { ctrlKey: true }));
    expect(useApp.getState().transforming).toBe(true);
    onShortcut(press("Enter"));
    expect(useApp.getState()).toMatchObject({ transforming: false, tool: "move" });
  });
});

describe("Enter and Esc", () => {
  it("never change the tool: the eraser stays the eraser", () => {
    for (const tool of ["eraser", "brush", "fill", "marquee", "hand", "move"] as const) {
      useApp.getState().setTool(tool);
      onShortcut(press("Enter"));
      onShortcut(press("Escape"));
      expect(useApp.getState().tool).toBe(tool);
    }
  });

  it("Enter after Ctrl+T from the eraser gives the eraser back", () => {
    useApp.getState().setTool("eraser");
    onShortcut(press("t", { ctrlKey: true }));
    onShortcut(press("Enter"));
    expect(useApp.getState().tool).toBe("eraser");
  });
});

describe("D", () => {
  it("puts the colour pair back to white over black, with any tool", () => {
    for (const tool of ["brush", "move", "fill"] as const) {
      useApp.getState().setTool(tool);
      useApp.getState().setBrush({ colour: "#ff0000", background: "#0000ff" });
      onShortcut(press("d"));
      expect(useApp.getState().brush).toMatchObject({ colour: "#ffffff", background: "#000000" });
    }
  });

  it("is described the same way everywhere", () => {
    expect(DEFAULT_COLOURS_KEY).toBe("`D`: default colours (white over black)");
    expect(TOOLS.find((t) => t.tool === "brush")!.keys).toContain(DEFAULT_COLOURS_KEY);
    expect(TOOLS.find((t) => t.tool === "fill")!.keys).toContain(DEFAULT_COLOURS_KEY);
  });
});

describe("switching tools", () => {
  it("puts away an armed eyedropper: the next click is the new tool's", () => {
    useApp.getState().setEyedropper({ pick: () => {} } as any);
    onShortcut(press("b"));
    expect(useApp.getState().tool).toBe("brush");
    expect(useApp.getState().eyedropper).toBeNull();
    useApp.getState().setEyedropper({ pick: () => {} } as any);
    useApp.getState().setTool("marquee"); // the tool bar
    expect(useApp.getState().eyedropper).toBeNull();
  });
});
