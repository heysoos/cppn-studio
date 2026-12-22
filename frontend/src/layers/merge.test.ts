// Merge, Merge visible and Stamp visible in the page: what they take, their keys, and what is told while they run.
import { beforeEach, describe, expect, it, vi } from "vitest";
import { clearInside, copySelected, duplicateSelected, useUi } from "../actions";
import { Hold, swapped, type Shown } from "../render/hold";
import { onShortcut } from "../input/shortcuts";
import type { Doc, Frame, Layer } from "../protocol";
import { plan } from "../render/scheduler";
import { heldByMerge, MERGING, newGestureId, setSender, useApp } from "../state/store";
import { editText, startText, useTextEdit } from "../text/session";
import { TEXT_DEFAULTS } from "../text/model";
import { cppn, doc, stateMsg, T0 } from "../testDocs";
import { toMerge } from "./merge";

let sent: any[] = [];
const merges = () => sent.filter((m) => /merge|stamp/.test(m.cmd?.op ?? "")).map((m) => m.cmd);
function press(k: string, extra: Partial<KeyboardEvent> = {}): { defaultPrevented: boolean } {
  const event = { key: k, ctrlKey: true, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, ...extra } as any;
  event.preventDefault = () => (event.defaultPrevented = true);
  onShortcut(event);
  return event;
}
const pixels = (id: string, asset: string): Layer => ({ ...cppn(id), kind: "pixels", asset }) as unknown as Layer;
const load = (...layers: Layer[]) => useApp.getState().receive(stateMsg(doc(...layers)));

beforeEach(() => {
  vi.useRealTimers();
  sent = [];
  setSender((m) => sent.push(m));
  useUi.setState({ dialog: null, confirm: null });
  useTextEdit.setState({ editing: null });
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selectedId: null, selectedIds: [], solo: [], maskView: null, transforming: false, transformEdit: null, gestures: 0, message: null, merging: null, selection: null });
  load(cppn("a"), cppn("b"), cppn("c"));
  useApp.getState().select("c");
});

describe("which layers are merged", () => {
  const [a, b, c] = [cppn("a"), cppn("b"), cppn("c")];
  it("one layer goes into the one below it; the bottom one has none", () => {
    expect(toMerge([a, b, c], ["c"])).toEqual(["b", "c"]);
    expect(toMerge([a, b, c], ["a"])).toEqual([]);
    expect(toMerge([a, { ...b, visible: false }, c], ["c"])).toEqual([]);
    expect(toMerge([a, { ...b, target: true }, c], ["c"])).toEqual([]);
  });
  it("hidden layers and targets are left out, unless all are targets", () => {
    expect(toMerge([a, { ...b, visible: false }, c], ["c", "b", "a"])).toEqual(["a", "c"]);
    expect(toMerge([a, { ...b, target: true }, c], ["a", "b", "c"])).toEqual(["a", "c"]);
    expect(toMerge([a, { ...b, target: true }, { ...c, target: true }], ["b", "c"])).toEqual(["b", "c"]);
    expect(toMerge([{ ...a, visible: false }, { ...b, clip: true }, c], ["a", "b", "c"])).toEqual([]);
  });
});

describe("the keys", () => {
  it("Ctrl+E merges, Ctrl+Shift+E merges what shows, Ctrl+Alt+Shift+E stamps, Ctrl+Alt+Shift+S exports", () => {
    expect(press("e").defaultPrevented).toBe(true);
    expect(merges()).toEqual([{ op: "merge_layers", ids: ["c"] }]);
    useApp.setState({ lastAck: 99 });
    press("E", { shiftKey: true });
    expect(merges().at(-1)).toEqual({ op: "merge_visible" });
    press("E", { shiftKey: true, altKey: true });
    expect(merges().at(-1)).toEqual({ op: "stamp_visible" });
    press("S", { shiftKey: true, altKey: true });
    expect(useUi.getState().dialog).toBe("export");
  });
  it("on a keyboard where Ctrl+Alt is AltGr the key's place counts, and AltGr alone does nothing", () => {
    const altGr = { ctrlKey: false, altKey: false, getModifierState: ((m: string) => m === "AltGraph") as any };
    press("Ę", { ...altGr, shiftKey: true, code: "KeyE" });
    expect(merges()).toEqual([{ op: "stamp_visible" }]);
    press("Ś", { ...altGr, shiftKey: true, code: "KeyS" });
    expect(useUi.getState().dialog).toBe("export");
    useUi.setState({ dialog: null });
    useApp.setState({ lastAck: 99 });
    press("€", { ...altGr, code: "KeyE" });
    press("e", { altKey: true });
    expect(merges().length).toBe(1);
  });
  it("a held key merges once, and a second press waits for the first merge", () => {
    press("e");
    press("e", { repeat: true });
    press("e");
    expect(merges().length).toBe(1);
  });
  it("nothing happens in a free transform or during a drag", () => {
    useApp.getState().setTransforming(true);
    press("e");
    useApp.getState().setTransforming(false);
    const end = useApp.getState().holdGesture();
    press("e");
    end();
    expect(merges()).toEqual([]);
    press("e");
    expect(merges().length).toBe(1);
  });
  it("with nothing to merge it says so", () => {
    useApp.getState().select("a");
    press("e");
    expect(merges()).toEqual([]);
    expect(useApp.getState().message?.text).toBe("No visible layer below to merge into.");
  });
});

describe("while and after merging", () => {
  it("an open text edit is ended first; an empty new text is not merged", () => {
    const text = (t: string) => ({ ...cppn("t"), ...TEXT_DEFAULTS, kind: "text", text: t }) as unknown as Layer;
    for (const [typed, count] of [["Hi", 1], ["", 0]] as const) {
      sent = [];
      load(cppn("a"), text(typed));
      useApp.setState({ lastAck: 999 });
      useApp.getState().select("t");
      useTextEdit.setState({ editing: { id: "t", sel: { anchor: 0, focus: 0 }, gesture: "g", fresh: true, goalX: null } });
      press("e");
      expect(useTextEdit.getState().editing).toBeNull();
      expect(merges().length).toBe(count);
    }
  });
  it("a merge that takes a while says so until it is done", () => {
    vi.useFakeTimers();
    press("e");
    expect(useApp.getState().message).toBeNull();
    vi.advanceTimersByTime(400);
    expect(useApp.getState().message?.text).toBe(MERGING);
    useApp.getState().receive({ type: "notice", message: "Merging… 40%", kind: "info" });
    useApp.getState().receive(stateMsg(doc(cppn("a"), pixels("b", "m")), { ack: 1, created: "b" }));
    expect(useApp.getState().message).toBeNull();
  });
  it("the note stays when the merge is done", () => {
    press("e");
    useApp.getState().receive({ type: "notice", message: "Merged. The picture changed: x.", kind: "info" });
    useApp.getState().receive(stateMsg(doc(cppn("a"), pixels("b", "m")), { ack: 1, created: "b" }));
    expect(useApp.getState().message?.text).toMatch(/^Merged/);
  });
  it("the result is selected, and takes a merged layer's place in a solo", () => {
    useApp.getState().setSolo(["c"]);
    press("e");
    useApp.getState().receive(stateMsg(doc(cppn("a"), pixels("b", "m")), { ack: 1, created: "b" }));
    expect(useApp.getState()).toMatchObject({ selectedIds: ["b"], solo: ["b"] });
  });
  it("undo selects, and solos, what was before the merge; redo the result again", () => {
    const [a, b, c] = [cppn("a"), cppn("b"), cppn("c")];
    const reply = (...layers: Layer[]) => useApp.getState().receive(stateMsg(doc(...layers), { ack: useApp.getState().lastSeq }));
    const picked = () => useApp.getState().selectedIds;
    useApp.getState().setSolo(["c"]);
    useApp.getState().select("b", "toggle"); // c, then b: b is the main one
    press("e");
    useApp.getState().receive(stateMsg(doc(a, pixels("b", "m")), { ack: 1, created: "b" }));
    expect([picked(), useApp.getState().solo]).toEqual([["b"], ["b"]]);
    for (let i = 0; i < 2; i++) {
      reply(a, b, c);
      expect([picked(), useApp.getState().solo]).toEqual([["c", "b"], ["c"]]);
      reply(a, pixels("b", "m"));
      expect([picked(), useApp.getState().solo]).toEqual([["b"], ["b"]]);
    }
    // a jump back over a second merge, into the layer below
    press("e");
    useApp.getState().receive(stateMsg(doc(pixels("a", "n")), { ack: useApp.getState().lastSeq, created: "a" }));
    expect(picked()).toEqual(["a"]);
    reply(a, b, c);
    expect(picked()).toEqual(["c", "b"]);
    reply(pixels("a", "n"));
    expect(picked()).toEqual(["a"]);
  });
  it("undo leaves a selection made since alone", () => {
    press("e");
    useApp.getState().receive(stateMsg(doc(cppn("a"), pixels("b", "m")), { ack: 1, created: "b" }));
    useApp.getState().select("a");
    load(cppn("a"), cppn("b"), cppn("c"));
    expect(useApp.getState().selectedIds).toEqual(["a"]);
  });
  it("the canvas keeps its picture until those of the new layers are here", () => {
    const [before, after] = [doc(cppn("a"), cppn("b"), cppn("c")), doc(cppn("a"), pixels("b", "m"))];
    expect(swapped(before, after)).toBe(true);
    expect(swapped(after, before)).toBe(true);
    expect(swapped(before, doc(...before.layers.slice(1)))).toBe(false); // a delete
    expect(swapped(before, doc(...before.layers, pixels("s", "m")))).toBe(false); // a stamp
  });
});

describe("work done during a merge", () => {
  const app = () => useApp.getState();
  const cmds = () => sent.filter((m) => m.type === "cmd").map((m) => m.cmd);
  /** Merge c into b, and forget what was sent for it. */
  const start = () => {
    press("e");
    sent = [];
  };
  const finish = () => app().receive(stateMsg(doc(cppn("a"), pixels("b", "m")), { ack: app().lastSeq, created: "b" }));

  it("nothing is begun on a layer being merged, and the note says why", () => {
    start();
    const before = app().doc;
    for (const id of ["b", "c"]) {
      app().sendCmd({ op: "set_layer", id, props: { opacity: 0.5 } });
      app().sendCmd({ op: "paint", id, on: "layer", points: [[0, 0]], size: 1, opacity: 1, erase: false });
      app().sendCmd({ op: "remove_layer", id });
      app().sendCmd({ op: "add_pixels", above: id, id: "p" });
      app().sendCmd({ op: "set_mask", id: "a", mask: { layer: id } });
      app().sendCmd({ op: "duplicate_layers", copies: [{ id, copy: "x" }] });
      expect(heldByMerge([id])).toBe(true);
    }
    app().sendCmd({ op: "move_layer", id: "a", index: 2 }); // the list will be shorter
    expect([sent, app().doc, app().message?.text]).toEqual([[], before, MERGING]);
  });
  it("copies, clears, transforms and typing do not begin either", () => {
    start();
    useApp.setState({ selection: { shape: "rect", box: [0, 0, 1, 1] } });
    copySelected();
    copySelected(true);
    clearInside(app());
    duplicateSelected();
    app().setTransforming(true);
    editText({ ...cppn("c"), kind: "text", text: "Hi" } as any);
    startText(T0, null);
    expect([sent, app().transforming, app().selectedIds, useTextEdit.getState().editing]).toEqual([[], false, ["c"], null]);
  });
  it("other layers go on being edited, and all layers once the merge is done", () => {
    start();
    app().select("a");
    app().sendCmd({ op: "set_layer", id: "a", props: { opacity: 0.5 } }, newGestureId());
    expect(cmds().length).toBe(1);
    expect(heldByMerge(["b"])).toBe(true); // the document here is still the old one
    finish();
    app().sendCmd({ op: "set_layer", id: "b", props: { opacity: 0.5 } });
    expect([cmds().length, heldByMerge(["b", "c"])]).toEqual([2, false]);
  });
  it("a stamp takes no layer away: everything stays editable", () => {
    press("E", { shiftKey: true, altKey: true });
    sent = [];
    app().sendCmd({ op: "set_layer", id: "c", props: { opacity: 0.5 } });
    app().sendCmd({ op: "move_layer", id: "a", index: 2 });
    expect(cmds().length).toBe(2);
  });
});

describe("the canvas until the new pictures are here", () => {
  const [a, b, c] = [{ ...cppn("a"), opacity: 0.9 } as Layer, pixels("b", "b0"), pixels("c", "c0")];
  const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 300, height: 200 };
  const view = { cx: 0, cy: 0, zoom: 100, width: 300, height: 200, dpr: 1 };
  const old = { layers: new Map(["a", "b", "c"].map((id) => [id, { key: `${id}0`, region }])), masks: new Map() };
  const shown = (d: Doc, keys: Record<string, string>, solo: string[] = []): Shown => ({ doc: d, solo, renderKeys: keys, maskKeys: {} });
  const before = shown(doc(a, b, c), { a: "a0", b: "b0", c: "c0" });
  const after = shown(doc(a, pixels("b", "m")), { a: "a0", b: "b1" });
  const frame = (layer: string, key: string, final = true) => ({ header: { kind: "layer", layer, key, region, req: 1, width: 1, height: 1, final }, pixels: new Uint8Array() }) as Frame;
  const over = (h: Hold, state: Shown) => h.over(state, (keys) => plan({ doc: state.doc, ...keys, view, ...h.cached(old) }));
  const order = (h: Hold) => h.doc.layers.map((l) => l.id);

  it("the merged layers stay until the result's picture comes, however long that takes", () => {
    const h = new Hold(before, after);
    expect([order(h), over(h, after)]).toEqual([["a", "b", "c"], false]);
    expect(h.shown(after).renderKeys).toEqual({ a: "a0", b: "b0", c: "c0" });
    h.take("layer", frame("b", "b1", false), 1, "b1"); // a rough pass
    expect(over(h, after)).toBe(false);
    h.take("layer", frame("b", "b1"), 1, "b1");
    expect([over(h, after), h.taken().layers.length]).toEqual([true, 1]);
  });
  it("a layer painted on during the merge is drawn as it is, not held", () => {
    const canvas = { ...before, doc: doc(pixels("a", "plain"), b, c) };
    const h = new Hold(canvas, shown(doc(pixels("a", "painted"), pixels("b", "m")), {}), [["b", "c"], ["a", "x"]]);
    expect([h.was, [...h.now]]).toEqual([["b", "c"], ["b"]]);
  });
  it("an undo waits for every layer that comes back", () => {
    const h = new Hold(after, before);
    expect(order(h)).toEqual(["a", "b"]);
    h.take("layer", frame("b", "b0"), 1, "b0");
    expect(over(h, before)).toBe(false);
    h.take("layer", frame("c", "c0"), 1, "c0");
    expect(over(h, before)).toBe(true);
  });
  it("a layer in training is not waited for, whether merged or beside it", () => {
    const h = new Hold(before, after);
    h.take("layer", frame("b", "b1"), 1, "b1");
    expect(over(h, { ...after, renderKeys: { a: "a7", b: "b1" } })).toBe(true);
    const undone = new Hold(after, before);
    for (const id of ["b", "c"]) undone.take("layer", frame(id, `${id}0`), 1, `${id}0`);
    expect(over(undone, { ...before, renderKeys: { a: "a0", b: "b5", c: "c0" } })).toBe(true);
  });
  it("a picture that cannot be drawn is not waited for", () => {
    const h = new Hold(before, after);
    h.fail("layer", "b");
    expect(over(h, after)).toBe(true);
  });
  it("the other layers change as ever, and one made meanwhile lies above the result", () => {
    const h = new Hold(before, after);
    h.follow(doc({ ...a, opacity: 0.4 }, pixels("b", "m"), pixels("n", "")));
    expect([order(h), h.doc.layers[0].opacity]).toEqual([["a", "b", "c", "n"], 0.4]);
    h.follow(doc(pixels("b", "m"), pixels("n", "")));
    expect(order(h)).toEqual(["b", "c", "n"]);
  });
  it("moving the result moves what stands in for it; a stroke shows on the topmost", () => {
    const h = new Hold(before, after);
    for (const tx of [0.25, 0.5]) h.follow(doc(a, { ...pixels("b", "m"), transform: { ...T0, tx } }));
    expect(h.doc.layers.map((l) => l.transform.tx)).toEqual([0, 0.5, 0.5]);
    expect([h.standIn("b"), h.standIn("a")]).toEqual(["c", "a"]);
    h.take("layer", frame("b", "b1"), 1, "b1");
    h.struck(7);
    expect(over(h, after)).toBe(false);
    h.take("layer", frame("b", "b1"), 6, "b1"); // drawn without the stroke
    expect(over(h, after)).toBe(false);
    h.take("layer", frame("b", "b2"), 7, "b2");
    expect(over(h, { ...after, renderKeys: { a: "a0", b: "b2" } })).toBe(true);
  });
  it("a merge undone before its picture came waits for nothing", () => {
    const h = new Hold(before, after);
    expect(new Hold(h.shown(after), before).now.size).toBe(0);
  });
  it("what was soloed shows until then", () => {
    const h = new Hold({ ...before, solo: ["c"] }, { ...after, solo: after.solo });
    expect([h.shown(after).solo, h.shown({ ...after, solo: ["b"] }).solo]).toEqual([["c"], ["b", "c"]]);
  });
});
