import { describe, expect, it } from "vitest";
import type { HistoryRow } from "../protocol";
import { shownLosses } from "./lastLosses";

const history: HistoryRow[] = [
  [1, 0.9, { g1: 0.5 }],
  [2, 0.7, { g1: 0.4, g2: 0.3 }],
];

describe("the losses beside the run bar", () => {
  it("are the live ones while training", () => {
    expect(shownLosses({ status: "running", losses: { total: 0.6, objectives: { g1: 0.2 } } }, history)).toEqual({ total: 0.6, objectives: { g1: 0.2 } });
  });
  it("are the last ones the chart has when not training: after opening, undo, redo or a pause", () => {
    expect(shownLosses(null, history)).toEqual({ total: 0.7, objectives: { g1: 0.4, g2: 0.3 } });
    expect(shownLosses({ status: "paused", losses: { total: null, objectives: {} } }, history)).toEqual({ total: 0.7, objectives: { g1: 0.4, g2: 0.3 } });
  });
  it("are the status's own when there is no history to go by", () => {
    expect(shownLosses({ status: "paused", losses: { total: 0.5, objectives: { g1: 0.1 } } }, [])).toEqual({ total: 0.5, objectives: { g1: 0.1 } });
  });
  it("are none with no history at all", () => {
    expect(shownLosses(null, [])).toEqual({ total: undefined, objectives: {} });
  });
});
