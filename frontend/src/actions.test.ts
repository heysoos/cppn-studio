import { beforeEach, describe, expect, it } from "vitest";
import { copySelected, pasteLayers } from "./actions";
import { setSender, useApp } from "./state/store";
import { cppn, doc, stateMsg } from "./testDocs";

describe("copying and pasting layers", () => {
  let sent: any[] = [];
  beforeEach(() => {
    sent = [];
    setSender((m) => sent.push(m));
    useApp.setState({ doc: null, lastSeq: 0, selectedId: null, selectedIds: [], message: null });
    useApp.getState().receive(stateMsg(doc(cppn("a"), cppn("b"), cppn("c"))));
  });

  it("copies every selected layer in one go and says so", () => {
    useApp.getState().select("a");
    useApp.getState().select("c", "toggle");
    copySelected();
    expect(sent).toEqual([{ type: "copy", layers: ["a", "c"] }]);
    expect(useApp.getState().message).toEqual({ text: "Copied 2 layers", kind: "info" });
  });

  it("pastes once, above the selected layer, however many are selected", () => {
    useApp.getState().select("a");
    useApp.getState().select("b", "toggle");
    pasteLayers();
    expect(sent.map((m) => m.cmd)).toEqual([{ op: "paste_layers", above: "b" }]);
    expect(useApp.getState().doc!.layers.length).toBe(3); // the engine adds them: nothing is guessed here
  });
});
