import { describe, expect, it } from "vitest";
import { gridDots, samplingHint, type Samples } from "./samples";

const grid: Samples = { sampling: "grid", grid: [64, 43], box: [0, 0, 1, 1], count: 64 * 43, points: [] };

describe("gridDots", () => {
  it("draws every pixel of a small grid, centred in the box", () => {
    const { dots, every } = gridDots([0, 0, 1, 1], 4, 2, 0);
    expect(every).toBe(1);
    expect(dots).toHaveLength(8);
    expect(dots[0]).toEqual([0.125, 0.25]);
  });

  it("lets one dot stand for a block of pixels on a large grid", () => {
    const { dots, every } = gridDots([0, 0, 1, 1], 256, 171, 0, 40);
    expect(every).toBe(7);
    expect(dots).toHaveLength(Math.ceil(256 / 7) * Math.ceil(171 / 7));
  });

  it("keeps the dots inside the box it is given", () => {
    const { dots } = gridDots([0.1, 0.2, 0.4, 0.9], 20, 40, 0);
    for (const [x, y] of dots) {
      expect(x).toBeGreaterThan(0.1);
      expect(x).toBeLessThan(0.4);
      expect(y).toBeGreaterThan(0.2);
      expect(y).toBeLessThan(0.9);
    }
  });

  it("jitters the dots with position noise, the same way each time", () => {
    const still = gridDots([0, 0, 1, 1], 8, 8, 0).dots;
    const moved = gridDots([0, 0, 1, 1], 8, 8, 1).dots;
    expect(moved).not.toEqual(still);
    expect(gridDots([0, 0, 1, 1], 8, 8, 1).dots).toEqual(moved);
  });
});

describe("samplingHint", () => {
  it("counts the grid's pixels", () => {
    expect(samplingHint(grid, 1, false)).toBe("64 × 43 = 2,752 pixels a step, one dot each.");
    expect(samplingHint(grid, 7, true)).toBe("64 × 43 = 2,752 pixels a step, a dot for every 7 × 7, only where the mask shows.");
  });

  it("says where Area fitted its grid", () => {
    expect(samplingHint({ ...grid, sampling: "area", grid: [30, 64], count: 1920, box: [0, 0, 0.35, 1] }, 2, false)).toBe("Fitted to the targets: 30 × 64 = 1,920 pixels a step, a dot for every 2 × 2.");
  });

  it("counts scattered points and says how many are shown", () => {
    const s: Samples = { sampling: "scatter", grid: [64, 43], box: [0, 0, 1, 1], count: 4096, points: Array(600).fill([0.5, 0.5]) };
    expect(samplingHint(s, 1, false)).toBe("4,096 points a step, drawn afresh each step, denser where the target has detail. 600 of one step shown.");
    expect(samplingHint({ ...s, count: 300, points: Array(300).fill([0.5, 0.5]) }, 1, false)).toBe("300 points a step, drawn afresh each step, denser where the target has detail.");
  });
});

describe("scattered points beside goals that cannot be scattered", () => {
  it("names which goal the points are for and which trains on the fitted box", () => {
    const s: Samples = { sampling: "scatter", grid: [64, 43], box: [0, 0, 1, 1], count: 4096, points: Array(600).fill([0.5, 0.5]), scattered: ["keep"], fitted: ["edges"], fitted_box: [0.1, 0.1, 0.5, 0.9] };
    expect(samplingHint(s, 1, false, { keep: "Original", edges: "Targets" })).toBe(
      "4,096 points a step for Original, drawn afresh each step, denser where the target has detail. 600 of one step shown. Targets compares whole pictures: it trains on the box.",
    );
  });
});

describe("the last samples of each layer", () => {
  it("are remembered, so coming back to the picture shows them at once", async () => {
    const { recallSamples, rememberSamples } = await import("./samples");
    expect(recallSamples("nobody")).toBeNull();
    const s = { sampling: "area", grid: [4, 3], box: [0.2, 0.1, 0.8, 0.9], count: 12, points: [] } as const;
    rememberSamples("L1", s as never);
    expect(recallSamples("L1")).toEqual(s);
    expect(recallSamples("L2")).toBeNull();
  });
});
