// Leaving an open free transform asks first, as Photoshop does: "Apply the transformation?" with
// Don't Apply, Cancel and Apply. Enter applies, Esc cancels.
import { renderToStaticMarkup } from "react-dom/server";
import { createElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { afterTransform, chooseTool, confirmKey, saveProject, useUi, type Confirm } from "./actions";
import { ConfirmBox } from "./components/Dialogs";
import { DEFAULT_BRUSH } from "./state/brush";
import { setSender, useApp } from "./state/store";
import { T0, cppn, doc, stateMsg } from "./testDocs";
import { onShortcut } from "./input/shortcuts";

const socketSent = vi.hoisted(() => [] as any[]);
vi.mock("./net/socket", () => ({ send: (m: any) => socketSent.push(m), pick: async () => null, uploadAsset: async () => null }));

let sent: any[] = [];
const flush = () => new Promise((r) => setTimeout(r, 0));
function press(k: string, extra: Partial<KeyboardEvent> = {}): KeyboardEvent {
  const event = { key: k, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, ...extra } as any;
  event.preventDefault = () => (event.defaultPrevented = true);
  return event;
}

beforeEach(() => {
  sent = [];
  socketSent.length = 0;
  setSender((m) => sent.push(m));
  useUi.setState({ confirm: null, dialog: null });
  useApp.setState({ doc: null, lastSeq: 0, selectedId: null, selectedIds: [], tool: "move", transforming: false, transformEdit: null, selection: null, brush: { ...DEFAULT_BRUSH } });
  useApp.getState().receive(stateMsg(doc(cppn("a"), cppn("b"))));
  useApp.getState().select("b");
});

/** Ctrl+T, then a drag that moves layer b. */
function transformB() {
  useApp.getState().setTransforming(true);
  const gesture = useApp.getState().transformEdit!.gesture;
  useApp.getState().sendCmd({ op: "set_layer", id: "b", props: { transform: { ...T0, tx: 0.4 } } }, gesture);
  return gesture;
}

describe("picking a tool during a free transform", () => {
  it("asks first; nothing changes while the question is open", () => {
    transformB();
    onShortcut(press("b"));
    const ask = useUi.getState().confirm!;
    expect(ask).toMatchObject({ title: "Apply the transformation?", ok: "Apply", other: "Don't Apply" });
    expect(useApp.getState()).toMatchObject({ transforming: true, tool: "move" });
  });

  it("Apply keeps the transform and picks the tool", async () => {
    const gesture = transformB();
    chooseTool("brush");
    const before = sent.length;
    useUi.getState().confirm!.resolve(true);
    await flush();
    expect(useUi.getState().confirm).toBeNull();
    expect(useApp.getState()).toMatchObject({ transforming: false, tool: "brush" });
    expect(useApp.getState().doc!.layers[1].transform.tx).toBe(0.4);
    expect(sent.slice(before).some((m) => m.gesture === gesture)).toBe(false);
  });

  it("Don't Apply puts the layer back and picks the tool", async () => {
    transformB();
    chooseTool("brush");
    useUi.getState().confirm!.resolve("other");
    await flush();
    expect(useApp.getState()).toMatchObject({ transforming: false, tool: "brush" });
    expect(useApp.getState().doc!.layers[1].transform).toEqual(T0);
  });

  it("Cancel leaves the transform open and the tool as it was", async () => {
    transformB();
    chooseTool("brush");
    useUi.getState().confirm!.resolve(false);
    await flush();
    expect(useApp.getState()).toMatchObject({ transforming: true, tool: "move" });
    expect(useApp.getState().doc!.layers[1].transform.tx).toBe(0.4);
  });

  it("with the transform set aside a tool (Ctrl+T from the eraser), Apply still picks the new tool", async () => {
    useApp.getState().setTool("eraser");
    transformB();
    chooseTool("brush");
    useUi.getState().confirm!.resolve(true);
    await flush();
    expect(useApp.getState()).toMatchObject({ transforming: false, tool: "brush" });
  });

  it("without a transform picks at once, asking nothing", () => {
    chooseTool("fill");
    expect(useUi.getState().confirm).toBeNull();
    expect(useApp.getState().tool).toBe("fill");
  });

  it("shortcuts wait while the question is open", () => {
    transformB();
    onShortcut(press("b"));
    onShortcut(press("Escape")); // the dialog's, not the transform's
    expect(useApp.getState().transforming).toBe(true);
    expect(useApp.getState().doc!.layers[1].transform.tx).toBe(0.4);
  });
});

describe("other ways out of a transform ask too", () => {
  it("selecting another layer", async () => {
    transformB();
    afterTransform(() => useApp.getState().select("a"));
    expect(useApp.getState().selectedId).toBe("b");
    useUi.getState().confirm!.resolve(true);
    await flush();
    expect(useApp.getState().selectedId).toBe("a");
    expect(useApp.getState().transforming).toBe(false);
  });

  it("saving: Cancel saves nothing", async () => {
    transformB();
    useApp.setState({ project: { ...useApp.getState().project, path: "x.cppn" } });
    const saving = saveProject();
    await flush();
    useUi.getState().confirm!.resolve(false);
    await saving;
    expect(socketSent.some((m) => m.type === "save")).toBe(false);
    expect(useApp.getState().transforming).toBe(true);
  });

  it("saving: Apply ends the transform, then saves", async () => {
    transformB();
    useApp.setState({ project: { ...useApp.getState().project, path: "x.cppn" } });
    const saving = saveProject();
    await flush();
    useUi.getState().confirm!.resolve(true);
    await saving;
    expect(socketSent.some((m) => m.type === "save")).toBe(true);
    expect(useApp.getState().transforming).toBe(false);
  });

  it("Ctrl+Alt+Shift+S (export)", async () => {
    transformB();
    onShortcut(press("S", { ctrlKey: true, altKey: true, shiftKey: true }));
    expect(useUi.getState().dialog).toBeNull();
    useUi.getState().confirm!.resolve(true);
    await flush();
    expect(useUi.getState().dialog).toBe("export");
  });
});

describe("the question", () => {
  it("is the confirm dialog with three buttons: Don't Apply, Cancel, Apply; a terse caption", () => {
    const html = renderToStaticMarkup(createElement(ConfirmBox, { confirm: { title: "Apply the transformation?", text: "`Enter`: apply · `Esc`: cancel", ok: "Apply", other: "Don't Apply", resolve: () => {} } }));
    const order = ["Don&#x27;t Apply", ">Cancel<", ">Apply<"].map((s) => html.indexOf(s));
    expect(order.every((i) => i >= 0)).toBe(true);
    expect([...order].sort((x, y) => x - y)).toEqual(order);
    expect(html).toContain('<kbd class="key" data-tight="">Enter</kbd>: apply · <kbd class="key" data-tight="">Esc</kbd>: cancel');
  });

  it("Enter is the default button (Apply, Reroll), Esc cancels", () => {
    const reroll: Confirm = { title: "Reroll this layer?", text: "", ok: "Reroll", resolve: () => {} };
    expect(confirmKey("Enter", reroll)).toBe(true);
    expect(confirmKey("Escape", reroll)).toBe(false);
    expect(confirmKey("a", reroll)).toBeUndefined();
    expect(confirmKey("Enter", { ...reroll, enter: false })).toBeUndefined(); // Discard changes: never by Enter
  });
});

describe("the edit keys during a free transform", () => {
  it("Ctrl+Z takes the transform back to where it began and stays in it; nothing is undone", () => {
    const gesture = transformB();
    onShortcut(press("z", { ctrlKey: true }));
    expect(socketSent.some((m) => m.type === "undo")).toBe(false);
    expect(useApp.getState()).toMatchObject({ transforming: true, tool: "move" });
    expect(useApp.getState().doc!.layers[1].transform).toEqual(T0);
    expect(sent.at(-1)).toMatchObject({ gesture, cmd: { op: "set_layer", id: "b" } });
  });

  it("redo does nothing", () => {
    transformB();
    onShortcut(press("z", { ctrlKey: true, shiftKey: true }));
    onShortcut(press("y", { ctrlKey: true }));
    expect(socketSent.some((m) => m.type === "redo")).toBe(false);
    expect(useApp.getState().doc!.layers[1].transform.tx).toBe(0.4);
  });

  it("Delete and Ctrl+D do nothing (Photoshop greys them out)", () => {
    transformB();
    const before = sent.length;
    onShortcut(press("Delete"));
    onShortcut(press("d", { ctrlKey: true }));
    expect(sent.slice(before).some((m) => m.cmd && (m.cmd.op === "remove_layer" || m.cmd.op === "duplicate_layer"))).toBe(false);
    expect(useApp.getState().doc!.layers.length).toBe(2);
  });

  it("typing into a text layer asks first", async () => {
    const { typeInto } = await import("./text/session");
    transformB();
    typeInto({ id: "b", kind: "text", text: "" } as any);
    expect(useUi.getState().confirm).toMatchObject({ title: "Apply the transformation?" });
    expect(useApp.getState().tool).toBe("move");
  });
});
