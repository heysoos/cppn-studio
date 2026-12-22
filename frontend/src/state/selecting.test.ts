// What goes by the selection waits for one the engine is still working out, and is then done in order.
import { beforeEach, describe, expect, it } from "vitest";
import { invertSelected, selectPixels } from "../actions";
import { onShortcut } from "../input/shortcuts";
import { setCover } from "../render/covers";
import { cppn, doc, stateMsg } from "../testDocs";
import { DEFAULT_BRUSH } from "./brush";
import { dropHeld, selectionPending, whenSelected } from "./selecting";
import type { Selection } from "./selection";
import { setSender, useApp } from "./store";

const PICTURE: Selection = { shape: "pixels", asset: "aa", box: [-1, -1, 1, 1] };
let sent: any[] = [];
const ops = () => sent.filter((m) => m.type === "cmd").map((m) => m.cmd.op);
const press = (key: string, extra = {}) => onShortcut({ key, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, preventDefault() {}, ...extra } as any);
const answer = (selection: Selection | null) => useApp.getState().receive({ ...stateMsg({ ...doc(cppn("a"), cppn("b")), selection }), ack: useApp.getState().lastSeq } as any);

beforeEach(() => {
  sent = [];
  dropHeld();
  setSender((m) => sent.push(m));
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selecting: 0, selectedId: null, selectedIds: [], selection: null, lastSelection: null, quick: null, tool: "move", transforming: false, brush: { ...DEFAULT_BRUSH } });
  useApp.getState().receive(stateMsg(doc(cppn("a"), cppn("b"))));
  setCover("aa", { levels: [], width: 4, height: 4, strongest: 1 });
});

describe("a selection only the engine can work out", () => {
  it("is asked for with the mode the keys give, without choosing the layer", () => {
    const before = useApp.getState().selectedId;
    for (const [keys, mode] of [[{}, "new"], [{ shiftKey: true }, "add"], [{ altKey: true }, "subtract"], [{ shiftKey: true, altKey: true }, "intersect"]] as const) {
      selectPixels("a", "layer", keys);
      expect(sent.at(-1).cmd).toEqual({ op: "select_pixels", id: "a", on: "layer", mode });
    }
    expect(useApp.getState().selectedId).toBe(before);
  });

  it("holds the keys that go by it, and does them in the order they came", () => {
    selectPixels("a", "layer");
    expect(selectionPending(useApp.getState())).toBe(true);
    press("I", { ctrlKey: true, shiftKey: true });
    press("Delete");
    press("d", { ctrlKey: true });
    expect(ops()).toEqual(["select_pixels"]);
    answer(PICTURE);
    expect(ops()).toEqual(["select_pixels", "set_selection", "clear", "set_selection"]);
    const [, invert, clear, drop] = sent.map((m) => m.cmd);
    expect(invert.selection).toEqual({ ...PICTURE, invert: true });
    expect(clear.selection).toEqual({ ...PICTURE, invert: true });
    expect(drop.selection).toBeNull();
  });

  it("an arrow key that waited still moves the layer", () => {
    selectPixels("a", "layer");
    const event: any = { key: "ArrowRight", ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false };
    event.preventDefault = () => (event.defaultPrevented = true);
    onShortcut(event);
    answer(null);
    expect(ops()).toEqual(["select_pixels", "set_layer"]);
  });

  it("waits for the picture too, and goes on without one that is gone", () => {
    selectPixels("a", "layer");
    invertSelected();
    answer({ ...PICTURE, asset: "later" });
    expect(ops()).toEqual(["select_pixels"]);
    setCover("later", "gone");
    expect(ops()).toEqual(["select_pixels", "set_selection"]);
  });

  it("does not hold what has nothing to do with it", () => {
    selectPixels("a", "layer");
    press("b");
    expect(useApp.getState().tool).toBe("brush");
  });

  it("what a held one asks for itself comes before the rest", () => {
    const done: string[] = [];
    selectPixels("a", "layer");
    whenSelected(() => {
      done.push("first");
      whenSelected(() => done.push("its own"));
    });
    whenSelected(() => done.push("second"));
    answer(null);
    expect(done).toEqual(["first", "its own", "second"]);
  });

  it("moving a layer meanwhile does not carry the old selection over the new one", () => {
    useApp.getState().setSelection({ shape: "rect", box: [0, 0, 1, 1] });
    selectPixels("a", "layer");
    sent = [];
    useApp.getState().sendCmd({ op: "set_layer", id: useApp.getState().selectedId!, props: { transform: { tx: 0.5 } } });
    expect(ops()).toEqual(["set_layer"]);
  });
});
