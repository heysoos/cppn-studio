import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { copySelected, cutSelected, pasteLayers } from "../actions";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";
import type { Layer } from "../protocol";
import { MARK, onCopy, pasteSource } from "./clipboard";
import { onClearing } from "../render/clearing";
import { onShortcut } from "./shortcuts";

const BOX = { shape: "rect" as const, box: [-0.5, -0.5, 0.5, 0.5] as [number, number, number, number] };
const paint = (id: string): Layer => ({ ...cppn(id), kind: "pixels", asset: "a1" } as unknown as Layer);

type FakeKey = KeyboardEvent & { defaultPrevented: boolean };

/** A keydown as the shortcut handler reads it (the tests run without a DOM). */
function key(k: string, extra: Partial<KeyboardEvent> = {}): FakeKey {
  const event = { key: k, ctrlKey: true, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, ...extra } as unknown as FakeKey;
  (event as any).preventDefault = () => {
    event.defaultPrevented = true;
  };
  return event;
}

describe("the marquee and the clipboard", () => {
  let sent: any[] = [];
  beforeEach(() => {
    sent = [];
    setSender((m: any) => m.cmd?.op !== "set_selection" && sent.push(m)); // selection changes have tests of their own
    useApp.setState({ doc: null, lastSeq: 0, selectedId: null, selectedIds: [], message: null, selection: null });
    useApp.getState().receive(stateMsg(doc(cppn("a"), paint("p"), cppn("c"))));
    useApp.getState().setBrush({ on: "layer" });
  });
  afterEach(() => vi.useRealTimers());

  it("a paste of copied pixels selects them, where they land", () => {
    useApp.getState().select("p");
    useApp.getState().setSelection(BOX);
    copySelected();
    useApp.getState().setSelection(null);
    pasteLayers();
    expect(useApp.getState().selection).toEqual(BOX);
    // a copy of whole layers pastes them without touching the selection
    useApp.getState().select("a");
    useApp.getState().setSelection(null);
    copySelected();
    pasteLayers();
    expect(useApp.getState().selection).toBeNull();
  });

  it("the selection follows the selected layer when it is moved, and back on undo", () => {
    useApp.getState().select("p");
    useApp.getState().setSelection(BOX);
    useApp.getState().sendCmd({ op: "set_layer", id: "p", props: { transform: { tx: 0.25 } } });
    expect(useApp.getState().selection!.box).toEqual([-0.25, -0.5, 0.75, 0.5]);
    // the engine's answer agrees: nothing moves twice
    useApp.getState().receive(stateMsg(useApp.getState().doc!, { ack: useApp.getState().lastSeq }));
    expect(useApp.getState().selection!.box).toEqual([-0.25, -0.5, 0.75, 0.5]);
    useApp.getState().receive(stateMsg({ ...doc(cppn("a"), paint("p"), cppn("c")), selection: BOX }, { ack: useApp.getState().lastSeq })); // undone
    expect(useApp.getState().selection!.box).toEqual(BOX.box);
  });

  it("Delete shows the cleared selection on the canvas at once, after sending it", () => {
    const shown: unknown[][] = [];
    const off = onClearing((...args) => shown.push([...args, sent.length]));
    useApp.getState().select("p");
    useApp.getState().setSelection(BOX);
    onShortcut(key("Delete", { ctrlKey: false }));
    off();
    expect(sent.at(-1).cmd).toMatchObject({ op: "clear", id: "p", on: "layer" });
    expect(shown).toEqual([["p", "layer", BOX, sent.length]]);
  });

  it("copies the pixels inside a selection, of the selected layer only", () => {
    useApp.getState().select("a");
    useApp.getState().select("c", "toggle");
    useApp.getState().setSelection(BOX);
    copySelected();
    expect(sent).toEqual([{ type: "copy", layers: ["c"], selection: BOX, on: "layer" }]);
  });

  it("copies the mask's pixels when the brush is on the mask", () => {
    useApp.getState().select("a");
    useApp.getState().setBrush({ on: "mask" });
    useApp.getState().setSelection(BOX);
    copySelected();
    expect(sent[0]).toMatchObject({ on: "mask", selection: BOX });
  });

  it("copies merged, with a selection or the whole canvas", () => {
    useApp.getState().select("a");
    copySelected(true);
    expect(sent[0]).toMatchObject({ type: "copy", merged: true, selection: { shape: "rect", box: [-1.5, -1, 1.5, 1] } });
  });

  it("without a selection copies whole layers, as before", () => {
    useApp.getState().select("a");
    copySelected();
    expect(sent).toEqual([{ type: "copy", layers: ["a"] }]);
  });

  it("cuts: copies, then clears inside the selection; a live layer is cleared through its mask by the engine", () => {
    useApp.getState().select("a");
    useApp.getState().setSelection(BOX);
    cutSelected();
    expect(sent[0]).toEqual({ type: "copy", layers: ["a"], selection: BOX, on: "layer" });
    expect(sent[1].cmd).toEqual({ op: "clear", id: "a", on: "layer", selection: BOX });
    sent = [];
    useApp.getState().select("p");
    cutSelected();
    expect(sent[1].cmd).toEqual({ op: "clear", id: "p", on: "layer", selection: BOX });
  });

  it("cut without a selection does nothing but say so", () => {
    useApp.getState().select("a");
    cutSelected();
    expect(sent).toEqual([]);
    expect(useApp.getState().message?.text).toMatch(/Select/);
  });

  it("Delete with a selection clears it on any kind of layer, never deletes the layer", () => {
    useApp.getState().select("a");
    useApp.getState().setSelection(BOX);
    onShortcut(key("Delete", { ctrlKey: false }));
    expect(sent.map((m) => m.cmd)).toEqual([{ op: "clear", id: "a", on: "layer", selection: BOX }]);
  });

  it("Ctrl+C, Ctrl+X and Ctrl+Shift+C go to the selection-aware copy, and let the browser's copy event through", () => {
    useApp.getState().select("p");
    useApp.getState().setSelection(BOX);
    const c = key("c");
    onShortcut(c);
    expect(c.defaultPrevented).toBe(false);
    onShortcut(key("C", { shiftKey: true }));
    onShortcut(key("x"));
    expect(sent.map((m) => m.type ?? m.cmd?.op)).toEqual(["copy", "copy", "copy", "cmd"]);
    expect(sent[1].merged).toBe(true);
  });

  it("Ctrl+V pastes our own clipboard when no paste event says otherwise", () => {
    vi.useFakeTimers();
    useApp.getState().select("a");
    onShortcut(key("v"));
    expect(sent).toEqual([]);
    vi.advanceTimersByTime(500);
    expect(sent.map((m) => m.cmd)).toEqual([{ op: "paste_layers", above: "a" }]);
  });

  it("marks the system clipboard as ours on copy", () => {
    const data = new Map<string, string>();
    const event = { target: null, clipboardData: { setData: (t: string, v: string) => data.set(t, v) }, preventDefault: vi.fn() } as unknown as ClipboardEvent;
    onCopy(event);
    expect(data.get(MARK)).toBeTruthy();
    expect(event.preventDefault).toHaveBeenCalled();
  });

  it("pastes an image from another app as an image, and our own copy as ours", () => {
    const png = new File([new Uint8Array([1])], "image.png", { type: "image/png" });
    expect(pasteSource([MARK], [])).toBe("ours");
    expect(pasteSource(["Files"], [png])).toBe("images");
    expect(pasteSource([MARK, "Files"], [png])).toBe("ours");
    expect(pasteSource(["text/plain"], [])).toBe("ours");
    expect(pasteSource(["Files"], [new File(["x"], "notes.txt", { type: "text/plain" })])).toBe("ours");
  });
});
