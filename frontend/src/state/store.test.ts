import { beforeEach, describe, expect, it } from "vitest";
import { applyLocal } from "../state/applyCmd";
import { setSender, useApp } from "../state/store";
import { T0, cppn, doc, stateMsg } from "../testDocs";

describe("store reconciliation", () => {
  let sent: any[] = [];
  beforeEach(() => {
    sent = [];
    setSender((m) => sent.push(m));
    useApp.setState({ doc: null, lastSeq: 0, selectedId: null, selectedIds: [], gestures: 0, message: null, needsFit: true });
    useApp.getState().receive(stateMsg(doc(cppn("a"), cppn("b"))));
  });

  it("Esc puts a transform back as it was, under the transform's own gesture", () => {
    const state = useApp.getState();
    state.setTransforming(true);
    const gesture = useApp.getState().transformEdit!.gesture;
    state.sendCmd({ op: "set_layer", id: "b", props: { transform: { tx: 0.4, scale_x: 2, scale_y: 2 } } }, gesture);
    useApp.getState().cancelTransform();
    expect(useApp.getState().transforming).toBe(false);
    expect(useApp.getState().transformEdit).toBeNull();
    const last = sent[sent.length - 1];
    expect(last).toMatchObject({ gesture, cmd: { op: "set_layer", id: "b", props: { transform: T0 } } });
    expect(useApp.getState().doc!.layers[1].transform).toEqual(T0);
  });

  it("Ctrl+T from the brush, fill, marquee or text tool transforms, then gives the tool back", () => {
    for (const tool of ["brush", "eraser", "fill", "marquee", "text"] as const) {
      useApp.getState().setTool(tool);
      useApp.getState().setTransforming(true);
      expect(useApp.getState().tool).toBe("move"); // a press on the canvas grabs the box, not paints
      expect(useApp.getState().transforming).toBe(true);
      useApp.getState().setTransforming(false);
      expect(useApp.getState().tool).toBe(tool);
      useApp.getState().setTransforming(true);
      useApp.getState().cancelTransform();
      expect(useApp.getState().tool).toBe(tool);
    }
    useApp.getState().setTool("hand");
    useApp.getState().setTransforming(true);
    expect(useApp.getState().tool).toBe("hand");
    useApp.getState().setTool("brush");
    useApp.getState().setTransforming(true);
    useApp.getState().setTool("marquee"); // picking a tool leaves transform mode with that tool
    expect(useApp.getState().transforming).toBe(false);
    expect(useApp.getState().tool).toBe("marquee");
  });

  it("selects a layer the engine made even when its reply arrives behind a newer edit", () => {
    useApp.getState().select("a");
    useApp.getState().sendCmd({ op: "add_pixels", above: "a", id: "p1" } as any);
    useApp.getState().sendCmd({ op: "paint", layer: "p1" } as any); // the stroke follows at once
    const made = doc(cppn("a"), { ...cppn("p1"), kind: "pixels" } as any, cppn("b"));
    useApp.getState().receive({ ...stateMsg(made), ack: 1, created: "p1" } as any); // stale: seq 2 is out
    expect(useApp.getState().selectedIds).toEqual(["a"]);
    useApp.getState().receive({ ...stateMsg(made), ack: 2 } as any);
    expect(useApp.getState().selectedIds).toEqual(["p1"]);
  });

  it("jumps to the layer that trains: selects it alone and opens its Train tab", () => {
    useApp.getState().select("b");
    useApp.getState().setPanelTab("network");
    useApp.setState({ training: { layer: "a", status: "running" } as any });
    useApp.getState().showTraining();
    expect(useApp.getState().selectedIds).toEqual(["a"]);
    expect(useApp.getState().panelTab).toBe("train");
    useApp.setState({ training: null });
    useApp.getState().setPanelTab("layer");
    useApp.getState().showTraining(); // nothing trains: nothing changes
    expect(useApp.getState().panelTab).toBe("layer");
  });

  it("keeps the recent projects the engine lists, for File > Open recent", () => {
    const recent = [{ path: "C:/art/a.cppn", name: "a.cppn", folder: "C:/art", thumb: "/api/recent/0/thumb?t=1" }];
    useApp.getState().receive({ type: "meta", presets: [], blendModes: [], recent });
    expect(useApp.getState().recent).toEqual(recent);
    useApp.getState().receive({ type: "meta", presets: [], blendModes: [] });
    expect(useApp.getState().recent).toEqual([]); // an older engine lists none
  });

  it("keeps the same effect catalogue object when meta comes again unchanged, so no shader is rebuilt", () => {
    const spec = { kind: "blur", label: "Blur", passes: ["void main() {}"] } as never;
    useApp.getState().receive({ type: "meta", presets: [], blendModes: [], effects: [spec] });
    const first = useApp.getState().effectCatalogue;
    useApp.getState().receive({ type: "meta", presets: [{ name: "new" } as never], blendModes: [], effects: [JSON.parse(JSON.stringify(spec))] });
    expect(useApp.getState().effectCatalogue).toBe(first);
    useApp.getState().receive({ type: "meta", presets: [], blendModes: [], effects: [{ ...(spec as object), passes: ["changed"] } as never] });
    expect(useApp.getState().effectCatalogue).not.toBe(first);
  });

  it("selects the top layer when a document arrives", () => {
    expect(useApp.getState().selectedId).toBe("b");
    expect(useApp.getState().renderKeys).toEqual({ a: "k-a", b: "k-b" });
  });

  it("solo is its own set of layers: selecting neither starts nor moves it", () => {
    const { setSolo, select } = useApp.getState();
    setSolo([]);
    select("a");
    expect(useApp.getState().solo).toEqual([]); // selecting alone never soloes
    setSolo(["a", "b"]);
    select("b");
    expect(useApp.getState()).toMatchObject({ solo: ["a", "b"], selectedId: "b" });
    setSolo([]);
    expect(useApp.getState()).toMatchObject({ solo: [], selectedId: "b" });
  });

  it("a new layer joins the solo so it can be seen, and a deleted one leaves it", () => {
    const { setSolo, receive } = useApp.getState();
    setSolo(["a"]);
    receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c")), { created: "c" }));
    expect(useApp.getState().solo).toEqual(["a", "c"]);
    receive(stateMsg(doc(cppn("b"), cppn("c"))));
    expect(useApp.getState().solo).toEqual(["c"]);
    setSolo([]);
    receive(stateMsg(doc(cppn("b"), cppn("c"), cppn("d")), { created: "d" }));
    expect(useApp.getState().solo).toEqual([]); // nothing soloed: a new layer starts none
  });

  it("applies an edit locally at once and sends it with an increasing sequence number", () => {
    const { sendCmd } = useApp.getState();
    sendCmd({ op: "set_layer", id: "a", props: { opacity: 0.5 } }, "g1");
    sendCmd({ op: "set_layer", id: "a", props: { opacity: 0.25 } }, "g1");
    expect(useApp.getState().doc!.layers[0].opacity).toBe(0.25);
    expect(sent.map((m) => [m.type, m.seq, m.gesture])).toEqual([
      ["cmd", 1, "g1"],
      ["cmd", 2, "g1"],
    ]);
  });

  it("ignores the engine's reply to an older edit while a newer one is in flight", () => {
    const { sendCmd, receive } = useApp.getState();
    const d = useApp.getState().doc!;
    sendCmd({ op: "set_layer", id: "a", props: { transform: { tx: 0.1 } } });
    sendCmd({ op: "set_layer", id: "a", props: { transform: { tx: 0.2 } } });
    receive(stateMsg(applyLocal(d, { op: "set_layer", id: "a", props: { transform: { tx: 0.1 } } }), { ack: 1 }));
    expect(useApp.getState().doc!.layers[0].transform.tx).toBe(0.2); // did not snap back
    receive(stateMsg(applyLocal(d, { op: "set_layer", id: "a", props: { transform: { tx: 0.2 } } }), { ack: 2, renderKeys: { a: "new", b: "k-b" } }));
    expect(useApp.getState().renderKeys.a).toBe("new");
  });

  it("shows the engine's state, and no message, when an edit is rejected quietly", () => {
    const { sendCmd, receive } = useApp.getState();
    const d = useApp.getState().doc!;
    sendCmd({ op: "set_layer", id: "a", props: { opacity: 7 } });
    receive({ type: "error", message: "opacity must be between 0 and 1", ack: 1, quiet: true });
    receive(stateMsg(d, { ack: 1 }));
    expect(useApp.getState().doc!.layers[0].opacity).toBe(1);
    expect(useApp.getState().message).toBeNull();
  });

  it("shows an error the engine does not mark quiet", () => {
    useApp.getState().receive({ type: "error", message: "could not open t.cppn" });
    expect(useApp.getState().message).toEqual({ text: "could not open t.cppn", kind: "error" });
  });

  it("selects a layer the engine just created, and falls back when the selection disappears", () => {
    const { receive } = useApp.getState();
    receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c")), { created: "c" }));
    expect(useApp.getState().selectedId).toBe("c");
    receive(stateMsg(doc(cppn("a"))));
    expect(useApp.getState().selectedId).toBe("a");
  });

  it("Delete selects the layer below, as Photoshop does; deleting the bottom one selects the new bottom", () => {
    const { receive, select, sendCmd } = useApp.getState();
    receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c"))));
    select("b");
    sendCmd({ op: "remove_layer", id: "b" });
    expect(useApp.getState().selectedIds).toEqual(["a"]);
    sendCmd({ op: "remove_layer", id: "a" });
    expect(useApp.getState().selectedIds).toEqual(["c"]);
  });

  it("deleting several selected layers selects the one below the lowest of them", () => {
    const { receive, select, sendCmd } = useApp.getState();
    receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c"), cppn("d"))));
    select("b");
    select("c", "toggle");
    for (const id of ["b", "c"]) sendCmd({ op: "remove_layer", id });
    expect(useApp.getState().selectedIds).toEqual(["a"]);
  });

  it("selects the layer and the effect an example is about", () => {
    const { receive } = useApp.getState();
    const fx = { id: "fx-1", kind: "threshold", params: {}, enabled: true };
    receive(stateMsg(doc(cppn("a"), cppn("t"), cppn("p", { effects: [fx] })), { created: "fx-1", select: "p" }));
    expect(useApp.getState()).toMatchObject({ selectedId: "p", selectedIds: ["p"], selectedEffect: { p: "fx-1" } });
  });

  it("delays renders until a gesture has settled", () => {
    const end = useApp.getState().holdGesture();
    expect(useApp.getState().gestures).toBe(1);
    const before = Date.now();
    end();
    expect(useApp.getState().gestures).toBe(0);
    expect(useApp.getState().settleAt).toBeGreaterThanOrEqual(before + 120);
  });

  it("ends a gesture once, however often its end is called", () => {
    // a drag dropped part-way (an undo during it) and then released ends its gesture twice:
    // the second must not end someone else's, nor the first be missed
    const { holdGesture } = useApp.getState();
    const slider = holdGesture();
    const drag = holdGesture();
    drag();
    drag();
    expect(useApp.getState().gestures).toBe(1);
    slider();
    expect(useApp.getState().gestures).toBe(0);
  });

  it("tracks export progress and clears it when done", () => {
    const { receive } = useApp.getState();
    receive({ type: "export_progress", stage: "image", done: 3, total: 20 });
    expect(useApp.getState().exporting).toEqual({ stage: "image", done: 3, total: 20 });
    receive({ type: "export_done", path: "out.tif" });
    expect(useApp.getState().exporting).toBeNull();
  });

  it("shows an export as running from the moment it is started until the engine says it ended", () => {
    const { beginExport, receive } = useApp.getState();
    beginExport();
    expect(useApp.getState().exporting).toEqual({ stage: "image", done: 0, total: 0 });
    receive({ type: "export_progress", stage: "image", done: 1, total: 4 });
    expect(useApp.getState().exporting).toEqual({ stage: "image", done: 1, total: 4 });
    receive({ type: "error", message: "export failed: out of memory" });
    expect(useApp.getState().exporting).toBeNull();
  });
});
