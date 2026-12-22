// What is selected, and soloed, as groups are made, undone and redone.
import { beforeEach, expect, it } from "vitest";
import { groupSelected, ungroupSelected } from "../actions";
import type { Layer } from "../protocol";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";

let sent: any[] = [];
const app = () => useApp.getState();
const plain = [cppn("a"), cppn("b"), cppn("c")];
const load = (layers: Layer[], extra = {}) => app().receive(stateMsg(doc(...layers), extra));
beforeEach(() => {
  sent = [];
  setSender((m) => sent.push(m));
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selectedId: null, selectedIds: [], solo: [], transforming: false, gestures: 0, message: null });
  load(plain);
  app().select("a");
  app().select("b", "toggle");
});

it("an undone group leaves its layers selected, and a redone one is selected again", () => {
  groupSelected();
  const made = app().doc!.layers;
  const id = sent[0].cmd.id;
  expect([app().selectedIds, made.map((l) => l.id)]).toEqual([[id], ["a", "b", id, "c"]]);
  load(made, { ack: 1, created: id });
  load(plain);
  expect(app().selectedIds).toEqual(["a", "b"]);
  load(made);
  expect(app().selectedIds).toEqual([id]);
});
it("so does an ungrouped one", () => {
  groupSelected();
  const made = app().doc!.layers;
  load(made, { ack: 1, created: sent[0].cmd.id });
  ungroupSelected();
  expect(app().selectedIds).toEqual(["a", "b"]);
  load(app().doc!.layers, { ack: 2 });
  load(made);
  expect(app().selectedIds).toEqual([sent[0].cmd.id]);
});
it("grouping under a solo shows no layer that was not soloed", () => {
  app().setSolo(["a"]);
  groupSelected();
  load(app().doc!.layers, { ack: 1, created: sent[0].cmd.id });
  expect(app().solo).toEqual(["a"]);
});
