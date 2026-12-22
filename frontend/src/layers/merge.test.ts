// Merge, Merge visible and Stamp visible in the page: what they take, their keys, and what is told while they run.
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useUi } from "../actions";
import { allHere, swapped } from "../render/hold";
import { onShortcut } from "../input/shortcuts";
import type { Layer } from "../protocol";
import { MERGING, setSender, useApp } from "../state/store";
import { useTextEdit } from "../text/session";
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
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selectedId: null, selectedIds: [], solo: [], maskView: null, transforming: false, transformEdit: null, gestures: 0, message: null });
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
    const region = { x0: 0, y0: 0, x1: 1, y1: 1, width: 1, height: 1 };
    const cached = (b: string) => ({ layers: new Map([["a", { key: "ka", region }], ["b", { key: b, region }]]), masks: new Map() });
    const shown = { ...after, layers: after.layers.map((l) => (l.id === "a" ? { ...l, transform: T0 } : l)) };
    expect(allHere(shown, { a: "ka", b: "new" }, {}, cached("old"))).toBe(false);
    expect(allHere(shown, { a: "ka", b: "new" }, {}, cached("new"))).toBe(true);
  });
});
