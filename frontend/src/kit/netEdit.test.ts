import { describe, expect, it } from "vitest";
import { addLayer, dragUnits, nextOutput, rerolls, sectionFor } from "./netEdit";

describe("the diagram's edits", () => {
  it("clicking the output steps through the output choices in order", () => {
    expect(nextOutput("rgb")).toBe("hsv");
    expect(nextOutput("hsv")).toBe("oklab");
    expect(nextOutput("oklab")).toBe("evenlab");
    expect(nextOutput("evenlab")).toBe("mono");
    expect(nextOutput("mono")).toBe("rgb");
  });

  it("dragging a layer up adds units, down takes them away: 40 px doubles or halves them", () => {
    expect(dragUnits(16, -40, false)).toBe(32);
    expect(dragUnits(16, 40, false)).toBe(8);
    expect(dragUnits(16, -40, true)).toBe(19); // Shift: four times finer
    expect(dragUnits(512, -5, false)).toBe(512); // as many as a layer may have
    expect(dragUnits(16, 1000, false)).toBe(3); // and as few
    expect(dragUnits(16, -1000, false)).toBe(512);
  });

  it("adds a layer as wide as the last", () => {
    expect(addLayer([8, 24])).toEqual([8, 24, 24]);
    expect(addLayer([])).toEqual([16]);
  });
});

describe("clicking a pill", () => {
  it("opens the section that edits it", () => {
    expect(sectionFor("input:2")).toBe("Inputs");
    expect(sectionFor("image:0")).toBe("Inputs");
    expect(sectionFor("z")).toBe("Inputs");
    expect(sectionFor("layer:1")).toBe("Architecture");
    expect(sectionFor("act:0")).toBe("Architecture");
    expect(sectionFor("out")).toBe("Output");
  });
});

describe("which changes start a trained layer again", () => {
  it("a new seed or new starting settings reroll it", () => {
    for (const props of [{ seed: 3 }, { activation: "sine" }, { first_omega0: 20 }, { fourier: true }, { fourier_scale: 4 }, { init: "he" }]) expect(rerolls(props)).toBe(true);
  });
  it("reshaping keeps its weights", () => {
    for (const props of [{ widths: [8, 8, 8] }, { z_dim: 8 }, { inputs: ["x"] }, { fourier_dim: 32 }, { alpha: true }, { output: "mono" }, { image_inputs: [] }]) expect(rerolls(props)).toBe(false);
  });
});
