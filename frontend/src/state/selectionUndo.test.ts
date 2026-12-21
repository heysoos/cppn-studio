// The marquee's selection lives in the document, so each change to it is an undo step (as in Photoshop).
import { beforeEach, describe, expect, it } from "vitest";
import { setSender, useApp } from "./store";
import { T0, cppn, doc, stateMsg } from "../testDocs";
import type { Selection } from "./selection";

const LEFT: Selection = { shape: "rect", box: [-1, -1, 0, 1] };
const RIGHT: Selection = { shape: "rect", box: [0, -1, 1, 1] };

describe("selection undo", () => {
  let sent: any[] = [];
  beforeEach(() => {
    sent = [];
    setSender((m) => sent.push(m));
    useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selectedId: null, selectedIds: [], selection: null, lastSelection: null });
    useApp.getState().receive(stateMsg(doc(cppn("a"), cppn("b"))));
  });

  it("a selection change is a command with its label, shown at once", () => {
    useApp.getState().setSelection(LEFT, "New selection");
    expect(sent.at(-1)).toMatchObject({ type: "cmd", cmd: { op: "set_selection", selection: LEFT, label: "New selection" } });
    expect(useApp.getState().selection).toEqual(LEFT);
    expect(useApp.getState().doc!.selection).toEqual(LEFT);
    useApp.getState().setSelection(null);
    expect(sent.at(-1)).toMatchObject({ cmd: { op: "set_selection", selection: null, label: "Deselect" } });
    expect(useApp.getState().lastSelection).toEqual(LEFT); // for Reselect
  });

  it("the selection the engine reports after an undo or redo is the one shown", () => {
    useApp.getState().setSelection(LEFT, "New selection");
    useApp.getState().setSelection(RIGHT, "New selection");
    const seq = useApp.getState().lastSeq;
    useApp.getState().receive({ ...stateMsg({ ...doc(cppn("a"), cppn("b")), selection: LEFT }), ack: seq } as any); // undone
    expect(useApp.getState().selection).toEqual(LEFT);
    useApp.getState().receive({ ...stateMsg(doc(cppn("a"), cppn("b"))), ack: seq } as any); // undone again
    expect(useApp.getState().selection).toBeNull();
  });

  it("keeps the selection it has when the engine reports the same one", () => {
    useApp.getState().setSelection(LEFT, "New selection");
    const shown = useApp.getState().selection;
    useApp.getState().receive({ ...stateMsg({ ...doc(cppn("a"), cppn("b")), selection: structuredClone(LEFT) }), ack: useApp.getState().lastSeq } as any);
    expect(useApp.getState().selection).toBe(shown);
  });

  it("moving the selected layer carries the selection with it in the same undo step", () => {
    useApp.getState().select("b");
    useApp.getState().setSelection(LEFT, "New selection");
    sent = [];
    useApp.getState().sendCmd({ op: "set_layer", id: "b", props: { transform: { ...T0, tx: 0.5 } } });
    expect(sent).toHaveLength(2);
    expect(sent[1].cmd.op).toBe("set_selection");
    expect(sent[1].gesture).toBeTruthy();
    expect(sent[0].gesture).toBe(sent[1].gesture);
    expect(useApp.getState().selection!.box[0]).toBeCloseTo(-0.5);
    expect(useApp.getState().doc!.selection).toEqual(useApp.getState().selection);
  });
});
