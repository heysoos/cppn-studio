import { beforeEach, describe, expect, it } from "vitest";
import { useUi } from "../actions";
import type { HistoryPatch, Step } from "../protocol";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";
import { goToStep } from "./go";
import { kindOf, moveKey, openingPlace, patched, rowOf, runs, shortLabel, shortList, useHistory } from "./steps";

const step = (id: number, label: string, on: string | null = "a", op = "paint"): Step => ({ id, label, op, layer: on, on });
const base = step(0, "Open a.cppn", null, "open");
const names = (steps: Step[], cur: number) => runs(steps, cur).map((r) => `${r.step.label}@${r.index}x${r.count}`);

describe("the short list", () => {
  const steps = [base, step(1, "Paint"), step(2, "Paint"), step(3, "Paint"), step(4, "Paint", "b"), step(5, "Erase"), step(6, "Paint"), step(7, "Paint")];

  it("folds the same edit to the same layer, running, into its newest step", () => {
    expect(names(steps, 7)).toEqual(["Paint@7x2", "Erase@5x1", "Paint@4x1", "Paint@3x3", "Open a.cppn@0x1"]);
  });

  it("begins a row at the current step, and never folds undone steps with done ones", () => {
    expect(names(steps, 2)).toEqual(["Paint@7x2", "Erase@5x1", "Paint@4x1", "Paint@3x1", "Paint@2x2", "Open a.cppn@0x1"]);
  });

  it("does not fold two layers of one name", () => {
    expect(runs([base, { ...step(1, "Paint", "a"), layer: "Pixels" }, { ...step(2, "Paint", "b"), layer: "Pixels" }], 2)).toHaveLength(3);
  });

  it("shows ten rows, with up to three undone ones above the current", () => {
    const many = [base, ...Array.from({ length: 30 }, (_, i) => step(i + 1, `Edit ${i + 1}`))];
    const at = (cur: number) => shortList(many, cur).map((r) => r.index);
    expect(at(30)).toEqual([30, 29, 28, 27, 26, 25, 24, 23, 22, 21]);
    expect(at(20)[0]).toBe(23);
    expect(at(0)).toEqual([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
    expect(shortList([base], 0)).toHaveLength(1);
  });
});

describe("a step's row", () => {
  it("has an icon for what it did, and a short name in the top bar", () => {
    expect([step(1, "Paint"), step(1, "Erase"), step(1, "New seed", "a", "reseed"), step(1, "Add layer", "a", "add_cppn"), base].map(kindOf)).toEqual(["brush", "eraser", "net", "layer", "open"]);
    expect([step(1, "Merge layers", "a", "merge_layers"), step(1, "Merge visible", "a", "merge_visible"), step(1, "Stamp visible", "a", "stamp_visible")].map(kindOf)).toEqual(["merge", "mergeVisible", "stamp"]);
    expect([shortLabel(base), shortLabel(step(1, "Change opacity", "a", "set_layer"))]).toEqual(["Open", "Change opacity"]);
  });
});

describe("the arrow keys in the short list", () => {
  const before = [base, step(1, "Fill"), step(2, "Erase"), step(3, "Paint")];
  const after = [...before, step(4, "Fill")];
  it("stay on their step when a new row comes on top", () => {
    const key = moveKey(shortList(before, 3), 3, null, 1, false);
    expect(key).toBe(2);
    expect([rowOf(shortList(before, 3), before, key), rowOf(shortList(after, 4), after, key)]).toEqual([1, 2]);
  });
  it("find a step that is now folded into a row", () => {
    const steps = [base, step(1, "Paint")];
    const more = [...steps, step(2, "Paint")];
    expect(rowOf(shortList(more, 2), more, 1)).toBe(0);
    expect(rowOf(shortList(more, 2), more, 99)).toBe(-1);
  });
  it("begin at the current step, stop at the ends, and start again when their step is gone", () => {
    const rows = shortList(before, 2);
    expect(moveKey(rows, 2, null, -1, false)).toBe(3);
    expect(moveKey(rows, 2, 0, 1, false)).toBe(0);
    expect(moveKey(rows, 2, 99, 1, false)).toBe(1);
  });
  it("pass over the undone steps during a run", () => {
    const rows = shortList(before, 1);
    expect(moveKey(rows, 1, null, -1, true)).toBe(1);
    expect(moveKey(rows, 1, null, 1, true)).toBe(0);
  });
});

describe("where the window opens", () => {
  it("is where the mockup has it, or just below the tool's bar", () => {
    expect(openingPlace(null, 910)).toEqual({ top: 48, height: 440 });
    expect(openingPlace({ bottom: 124 }, 910)).toEqual({ top: 130, height: 440 });
  });
  it("is shorter when there is less room below the bar", () => {
    expect(openingPlace({ bottom: 300 }, 700)).toEqual({ top: 306, height: 382 });
    expect(openingPlace({ bottom: 500 }, 600).height).toBe(180);
  });
});

describe("the history from the engine", () => {
  const sent: object[] = [];
  const receive = (history: HistoryPatch, extra = {}) => useApp.getState().receive(stateMsg(doc(cppn("a")), { history, ...extra }));
  beforeEach(() => {
    sent.length = 0;
    setSender((m) => sent.push(m));
    useHistory.setState({ steps: [], at: null, pictures: {}, open: false });
  });

  it("is patched: steps dropped at the front, kept, replaced and added", () => {
    const steps = [1, 2, 3, 4].map((i) => step(i, `Edit ${i}`));
    expect(patched(steps, { first: 2, keep: 2, steps: [step(9, "New")], at: 9 }).map((s) => s.id)).toEqual([2, 3, 9]);
    expect(patched(steps, { first: 7, keep: 0, steps: [step(7, "Open")], at: 7 }).map((s) => s.id)).toEqual([7]);
  });

  it("is taken from a state older than the edits on screen too, which is otherwise ignored", () => {
    receive({ first: 0, keep: 0, steps: [base], at: 0 });
    useApp.setState({ lastSeq: 5 });
    receive({ first: 0, keep: 1, steps: [step(1, "Paint")], at: 1 }, { ack: 3 });
    expect(useHistory.getState().at).toBe(1);
  });

  it("drops the pictures of steps that are gone", () => {
    receive({ first: 0, keep: 0, steps: [base, step(1, "Paint"), step(2, "Paint")], at: 2 });
    useApp.getState().receive({ type: "step_pictures", pictures: { "0": "p0", "1": "p1", "2": "p2" } });
    receive({ first: 0, keep: 2, steps: [step(3, "Fill")], at: 3 });
    expect(useHistory.getState().pictures).toEqual({ "0": "p0", "1": "p1" });
  });

  it("is gone to by the step's id", () => {
    receive({ first: 0, keep: 0, steps: [base, step(1, "Paint")], at: 1 });
    goToStep(0);
    expect(sent).toMatchObject([{ type: "jump", step: 0 }]);
  });

  it("is told of the step marked current too: a jump or an edit may still be on its way", () => {
    receive({ first: 0, keep: 0, steps: [base, step(1, "Paint")], at: 1 });
    goToStep(0);
    goToStep(1); // the answer to the first is not here yet
    expect(sent).toMatchObject([{ type: "jump", step: 0 }, { type: "jump", step: 1 }]);
  });

  it("asks nothing about an open transform for the step it is at, with nothing on its way", () => {
    receive({ first: 0, keep: 0, steps: [base, step(1, "Paint")], at: 1 });
    useApp.setState({ transforming: true, lastSeq: 3, lastAck: 3 });
    goToStep(1);
    expect([sent, useUi.getState().confirm]).toEqual([[], null]);
    useApp.setState({ transforming: false });
  });

  it("does not go to an undone step during a run, which would delete it", () => {
    receive({ first: 0, keep: 0, steps: [base, step(1, "Paint"), step(2, "Fill")], at: 1 });
    useApp.setState({ training: { layer: "a", status: "running" } as never });
    goToStep(2);
    expect(sent).toEqual([]);
    goToStep(0);
    useApp.setState({ training: null });
    goToStep(2);
    expect(sent).toMatchObject([{ type: "jump", step: 0 }, { type: "jump", step: 2 }]);
  });
});
