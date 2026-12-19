import { describe, expect, it } from "vitest";
import { channelChoices, toggleChannel, trainedChannels } from "./channels";

describe("the Trains chips", () => {
  it("carry each output's own colour", () => {
    const c = channelChoices(true);
    expect(c.map((o) => o.value)).toEqual(["r", "g", "b", "a"]);
    expect(c.map((o) => o.swatch)).toEqual(["var(--c-chan-r)", "var(--c-chan-g)", "var(--c-chan-b)", "var(--c-chan-a)"]);
    expect(c.some((o) => o.dim)).toBe(false);
  });

  it("dim transparency on a layer without it, and say why", () => {
    const a = channelChoices(false).find((o) => o.value === "a")!;
    expect(a.dim).toBe(true);
    expect(a.help).toMatch(/RGBA/);
  });
});

describe("which outputs an objective trains", () => {
  it("trains everything the layer has unless told otherwise", () => {
    expect(trainedChannels("", false)).toBe("rgb");
    expect(trainedChannels("", true)).toBe("rgba");
    expect(trainedChannels("a", true)).toBe("a");
    expect(trainedChannels("ga", false)).toBe("g"); // a layer without transparency has none to train
  });

  it("switches one output off and on, and goes back to 'all' when all are on", () => {
    expect(toggleChannel("", "a", true)).toBe("rgb");
    expect(toggleChannel("rgb", "a", true)).toBe("");
    expect(toggleChannel("", "g", false)).toBe("rb");
    expect(toggleChannel("rb", "g", false)).toBe("");
    expect(toggleChannel("r", "b", true)).toBe("rb");
  });

  it("never switches the last output off", () => {
    expect(toggleChannel("a", "a", true)).toBe("a");
    expect(toggleChannel("r", "r", false)).toBe("r");
  });
});
