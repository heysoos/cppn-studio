// Copies the page makes itself (Ctrl+J, Alt-drag): there at once, one undo step, gone when the engine says so.
import { beforeEach, describe, expect, it } from "vitest";
import { copyLayers, dropCopies, duplicateSelected, nudgeSelected } from "./actions";
import { onShortcut } from "./input/shortcuts";
import { lockMove, planCopies } from "./multi";
import { applyLocal } from "./state/applyCmd";
import { noteRedo, setSender, useApp } from "./state/store";
import { cppn, doc, stateMsg } from "./testDocs";
import { turnTo } from "./transformBox";

let sent: any[] = [];
const app = () => useApp.getState();
const ids = () => app().doc!.layers.map((l) => l.id);

function press(key: string, extra: object = {}) {
  const event: any = { key, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, repeat: false, target: null, defaultPrevented: false, ...extra };
  event.preventDefault = () => (event.defaultPrevented = true);
  onShortcut(event);
  return event;
}

beforeEach(() => {
  sent = [];
  setSender((m) => sent.push(m));
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selectedId: null, selectedIds: [], solo: [], madeLate: null, tool: "move", transforming: false, transformEdit: null, selection: null });
  app().receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c")), { renderKeys: { a: "ka", b: "kb", c: "kc" }, maskKeys: { a: null, b: "mb", c: null } }));
});

describe("a move held by Shift", () => {
  it("goes across, down or diagonal, whichever the drag mostly follows", () => {
    expect(lockMove(5, 1)).toEqual([5, 0]);
    expect(lockMove(-1, -6)).toEqual([0, -6]);
    expect(lockMove(4, -2)).toEqual([3, -3]);
    expect(lockMove(-3, 3)).toEqual([-3, 3]);
    expect(lockMove(0, 0)).toEqual([0, 0]);
  });
});

describe("a turn held by Shift", () => {
  const deg = (d: number) => (d * Math.PI) / 180;
  const at = (d: number): [number, number] => [Math.cos(deg(d)), Math.sin(deg(d))];
  it("ends on a 15° step of the layer's own angle, not of how far it was turned", () => {
    expect(turnTo([0, 0], at(0), at(20), deg(10), false)).toBeCloseTo(deg(30), 9);
    expect(turnTo([0, 0], at(0), at(37), deg(10), true)).toBeCloseTo(deg(45), 9);
    expect(Object.is(turnTo([0, 0], at(0), at(-2), 0, true), 0)).toBe(true);
  });
});

describe("where copies go", () => {
  let n = 0;
  const named = () => `n${++n}`;
  beforeEach(() => (n = 0));
  it("each right above its own layer", () => {
    expect(planCopies([cppn("a"), cppn("b"), cppn("c")], ["c", "a"], named)).toEqual([
      { source: "a", copy: "n1", above: "a" },
      { source: "c", copy: "n2", above: "c" },
    ]);
  });
  it("above everything clipped to it, with the clipped layers copied along clipped to the copy", () => {
    const layers = [cppn("a"), cppn("b", { clip: true }), cppn("c", { clip: true })];
    expect(planCopies(layers, ["a"], named)).toEqual([{ source: "a", copy: "n1", above: "c" }]);
    expect(planCopies(layers, ["a", "b"], named)).toEqual([
      { source: "a", copy: "n2", above: "c" },
      { source: "b", copy: "n3", above: "n2" },
    ]);
    expect(planCopies(layers, ["b"], named)).toEqual([{ source: "b", copy: "n4", above: "b" }]);
  });
});

describe("copies made in the page", () => {
  it("show at once with their source's pictures, selected, as one undo step", () => {
    app().select("a");
    app().select("b", "toggle");
    const made = copyLayers(app().selectedIds, "g");
    const [a2, b2] = made.map((c) => c.copy);
    expect(ids()).toEqual(["a", a2, "b", b2, "c"]);
    expect(app().selectedIds).toEqual([a2, b2]);
    expect(app().selectedId).toBe(b2);
    expect(app().renderKeys[a2]).toBe("ka");
    expect(app().maskKeys[b2]).toBe("mb");
    expect(sent.every((m) => m.gesture === "g" && m.cmd.op === "duplicate_layers")).toBe(true);
  });

  it("keep all of them selected when the engine answers, and give way to their sources when undone", () => {
    app().select("a");
    app().select("b", "toggle");
    const [a2, b2] = copyLayers(app().selectedIds, "g").map((c) => c.copy);
    const full = app().doc!;
    app().receive(stateMsg(full, { ack: 1, created: b2 } as any));
    expect(app().selectedIds).toEqual([a2, b2]);
    app().receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c")), { ack: 1 } as any));
    expect(app().selectedIds).toEqual(["a", "b"]);
  });

  it("go away when the engine refuses them", () => {
    app().select("a");
    copyLayers(app().selectedIds, "g");
    app().receive({ type: "error", message: "no", quiet: true, ack: 1 } as any);
    app().receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c")), { ack: 1 } as any));
    expect(ids()).toEqual(["a", "b", "c"]);
    expect(app().selectedIds).toEqual(["a"]);
  });

  it("join a solo of the layer they are made from", () => {
    useApp.setState({ solo: ["a"] });
    app().select("a");
    const [one] = copyLayers(app().selectedIds, "g");
    expect(app().solo).toEqual(["a", one.copy]);
  });

  it("are taken back in their own gesture, their sources selected again", () => {
    app().select("a");
    const made = copyLayers(app().selectedIds, "g");
    dropCopies(made, "g", ["a"]);
    expect(ids()).toEqual(["a", "b", "c"]);
    expect(app().selectedIds).toEqual(["a"]);
    expect(sent.map((m) => [m.cmd.op, m.gesture])).toEqual([["duplicate_layers", "g"], ["remove_layer", "g"]]);
  });

  it("mask themselves when their source does", () => {
    const own = cppn("a", { mask: { asset: "", layer: "a", channel: "luma", invert: false, linked: true, transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 } } as any });
    const out = applyLocal(doc(own), { op: "duplicate_layers", copies: [{ id: "a", copy: "z" }] });
    expect(out.layers[1]).toMatchObject({ id: "z", name: "a copy", mask: { layer: "z" } });
    expect(out.layers[0].mask!.layer).toBe("a");
    expect(applyLocal(out, { op: "duplicate_layers", copies: [{ id: "a", copy: "z" }] })).toBe(out); // the name is taken
  });
});

describe("Ctrl+J", () => {
  it("duplicates every selected layer, once however long it is held, and never reaches the browser", () => {
    app().select("a");
    app().select("c", "toggle");
    expect(press("j", { ctrlKey: true }).defaultPrevented).toBe(true);
    expect(press("j", { ctrlKey: true, repeat: true }).defaultPrevented).toBe(true);
    expect(ids().length).toBe(5);
    expect(new Set(sent.map((m) => m.gesture)).size).toBe(1);
  });
  it("does nothing in a free transform", () => {
    app().select("a");
    app().setTransforming(true);
    duplicateSelected();
    expect(ids().length).toBe(3);
  });
});

describe("arrow keys", () => {
  const tx = (id: string) => app().doc!.layers.find((l) => l.id === id)!.transform.tx;
  it("move the layers by pixels of the document, however far the view is zoomed", () => {
    app().select("a");
    for (const zoom of [50, 5000]) {
      useApp.setState({ viewport: { cx: 0, cy: 0, zoom } });
      const before = tx("a");
      nudgeSelected(1, 0, "g");
      expect(tx("a") - before).toBeCloseTo(2 / 2000, 12); // 2000 px tall, 2 units
    }
    const before = tx("a");
    press("ArrowLeft", { shiftKey: true });
    expect(tx("a") - before).toBeCloseTo(-10 * (2 / 2000), 12);
  });
  it("held, are one undo step; on another layer, another", () => {
    app().select("a");
    press("ArrowRight");
    const real = Date.now;
    Date.now = () => real() + 1000; // the wait before a held key repeats
    press("ArrowRight", { repeat: true });
    Date.now = real;
    app().select("b");
    press("ArrowRight");
    const steps = sent.map((m) => m.gesture);
    expect(steps[0]).toBe(steps[1]);
    expect(steps[2]).not.toBe(steps[0]);
  });
  it("leave the layer alone when a control has used them", () => {
    app().select("a");
    press("ArrowRight", { defaultPrevented: true });
    expect(sent).toEqual([]);
  });
});

describe("layers copied together", () => {
  it("read each other's copies: masks, image inputs and goals; other layers are read as before", () => {
    const mask = (layer: string) => ({ asset: "", layer, channel: "luma", invert: false, linked: true, transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 } }) as any;
    const b = cppn("b", { mask: mask("a"), train: { objectives: [{ id: "o", source: "layer", layer: "a" }, { id: "p", source: "layer", layer: "c" }] } as any });
    b.net.image_inputs = [{ asset: "", layer: "a", gain: 1 }, { asset: "", layer: "c", gain: 1 }];
    const d = doc(cppn("a"), b, cppn("c", { mask: mask("a") }));
    for (const order of [["a", "b"], ["b", "a"]]) {
      const out = applyLocal(d, { op: "duplicate_layers", copies: order.map((id) => ({ id, copy: `${id}2` })) });
      const made = out.layers.find((l) => l.id === "b2") as any;
      expect([made.mask.layer, ...made.net.image_inputs.map((i: any) => i.layer), ...made.train.objectives.map((o: any) => o.layer)]).toEqual(["a2", "a2", "c", "a2", "c"]);
      expect(out.layers.find((l) => l.id === "b")).toBe(b);
      expect(out.layers.find((l) => l.id === "c")!.mask!.layer).toBe("a");
    }
  });
  it("a copy of the bottom layer is never clipped to it", () => {
    const out = applyLocal(doc(cppn("a", { clip: true }), cppn("b", { clip: true })), { op: "duplicate_layers", copies: [{ id: "a", copy: "a2", above: "b" }, { id: "b", copy: "b2", above: "a2" }] });
    expect(out.layers.map((l) => [l.id, l.clip])).toEqual([["a", true], ["b", true], ["a2", false], ["b2", true]]);
  });
});

describe("what a late answer may select", () => {
  const three = () => doc(cppn("a"), cppn("b"), cppn("c"));
  const more = () => doc(cppn("a"), cppn("new"), cppn("b"), cppn("c"));
  it("a layer the engine made, but not once the user has selected something else", () => {
    app().select("a");
    app().sendCmd({ op: "add_cppn" });
    app().select("b");
    app().receive(stateMsg(more(), { ack: 1, created: "new" } as any));
    expect(app().selectedIds).toEqual(["b"]);
  });
  it("nor when it comes behind newer edits, nor when a press has taken hold of the same layer", () => {
    app().select("a");
    app().sendCmd({ op: "add_cppn" });
    app().keepSelection();
    app().sendCmd({ op: "set_layer", id: "a", props: { opacity: 0.5 } });
    app().receive(stateMsg(more(), { ack: 1, created: "new" } as any));
    app().receive(stateMsg(more(), { ack: 2 } as any));
    expect(app().selectedIds).toEqual(["a"]);
  });
  it("copies made again by redo, in the solo too; not after another choice", () => {
    for (const other of [false, true]) {
      app().receive(stateMsg(three(), { ack: app().lastSeq } as any));
      app().select("a");
      app().select("b", "toggle");
      useApp.setState({ solo: ["a", "b"] });
      const names = copyLayers(app().selectedIds, "g").map((c) => c.copy);
      const full = app().doc!;
      app().receive(stateMsg(full, { ack: app().lastSeq } as any));
      app().receive(stateMsg(three(), { ack: app().lastSeq } as any)); // undone
      expect(app().selectedIds).toEqual(["a", "b"]);
      noteRedo();
      if (other) app().select("c");
      const undo = { canUndo: true, canRedo: false, undoLabel: "Duplicate layers", redoLabel: null };
      app().receive(stateMsg(full, { ack: app().lastSeq, undo } as any));
      expect(app().selectedIds).toEqual(other ? ["c"] : names);
      expect(app().solo).toEqual(["a", "b", ...names]);
    }
  });
});

describe("a jump in the history past a duplication", () => {
  const step = (id: number, label: string) => ({ id, label, op: "", layer: null, on: null });
  it("selects the copies again, as redoing up to there does, and only then", () => {
    duplicateSelected();
    const copy = app().selectedId!;
    app().receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c")), { ack: app().lastSeq })); // undone
    expect(app().selectedId).toBe("c");
    noteRedo(7);
    const back = doc(cppn("a"), cppn("b"), cppn("c"), cppn(copy));
    app().receive(stateMsg(back, { ack: app().lastSeq, history: { first: 7, keep: 0, steps: [step(7, "Change opacity")], at: 7 } }));
    expect(app().selectedId).toBe(copy);
  });
});
