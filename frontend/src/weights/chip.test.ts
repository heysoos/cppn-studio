import { describe, expect, it } from "vitest";
import { chipState } from "./chip";

describe("the weights chip (Weights section and drawer header)", () => {
  it("says Training and the run's step while a run goes", () => {
    expect(chipState("trained", { status: "running", step: 140 }, 136)).toEqual({ status: "training", name: "Training", steps: 140 });
  });
  it("says Paused and the run's step while it is paused, as the Layers row does", () => {
    expect(chipState("trained", { status: "paused", step: 136 }, 120)).toEqual({ status: "paused", name: "Paused", steps: 136 });
    expect(chipState("edited", { status: "paused", step: 9 }, 0).name).toBe("Paused");
  });
  it("says where the weights stand once no run is going", () => {
    expect(chipState("trained", { status: "stopped", step: 136 }, 136)).toEqual({ status: "trained", name: "Trained", steps: 136 });
    expect(chipState("trained", null, 136)).toEqual({ status: "trained", name: "Trained", steps: 136 });
    expect(chipState("seed", null, 0)).toEqual({ status: "seed", name: "Seed", steps: 0 });
  });
});
