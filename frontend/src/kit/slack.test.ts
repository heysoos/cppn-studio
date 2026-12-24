import { describe, expect, it } from "vitest";
import { DEFAULT_TRAIN, trainOf, type TrainSpec } from "../protocol";
import { TRAIN } from "../settings/train";
import { bandPaths, slack } from "./slack";

describe("the weight constraint's band", () => {
  it("closes on the original at full strength and opens as it falls", () => {
    expect(slack(1)).toBe(1);
    expect(slack(0.7)).toBeGreaterThan(1);
    expect(slack(0.3)).toBeGreaterThan(slack(0.7));
    expect(slack(0)).toBe(Infinity);
  });
  it("draws finite numbers at every strength", () => {
    for (const s of [0, 0.01, 0.5, 1]) expect(Object.values(bandPaths(s, 280, 56)).join()).not.toMatch(/NaN|Infinity/);
  });
});

describe("training settings the document leaves out", () => {
  it("read as their defaults", () => {
    const { temperature: _t, weight_constraint: _w, ...sent } = DEFAULT_TRAIN;
    expect(trainOf({ ...sent, lr: 5 } as TrainSpec)).toEqual({ ...DEFAULT_TRAIN, lr: 5 });
    expect(trainOf(null)).toEqual(DEFAULT_TRAIN);
  });
  it("offer every optimiser the engine has", () => {
    expect(TRAIN.optimizer.options.map((o) => o.value)).toEqual(["adam", "sgd", "muon", "madam", "langevin"]);
  });
});
