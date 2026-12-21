import { describe, expect, it } from "vitest";
import { channelPanels, chartWords, linePoints, mirrorShapes, smoothPath, softBins, span, type GoalChartData } from "./goalChart";

describe("goal chart words", () => {
  it("names what a histogram counts and its ends", () => {
    const words = chartWords({ type: "histogram", of: "brightness", target: [], layer: [] });
    expect(words).toMatchObject({ caption: "Brightness histogram", ends: ["black", "white"], target: "target" });
    expect(chartWords({ type: "histogram", of: "red", target: [], layer: [] }).caption).toBe("Red histogram");
    expect(chartWords({ type: "histogram", of: "opacity", target: [], layer: [] }).ends).toEqual(["clear", "solid"]);
  });

  it("names edge strength and its ends for a Structure goal", () => {
    expect(chartWords({ type: "histogram", of: "edges", target: [], layer: [] })).toMatchObject({ caption: "Edge histogram", ends: ["flat", "sharp"] });
  });

  it("names each colour's histogram together", () => {
    const words = chartWords({ type: "channels", series: [{ of: "red", target: [], layer: [] }, { of: "green", target: [], layer: [] }, { of: "blue", target: [], layer: [] }, { of: "opacity", target: [], layer: [] }] });
    expect(words).toMatchObject({ caption: "RGBA histogram", ends: ["0", "1"], target: "target" });
    expect(chartWords({ type: "channels", series: [{ of: "red", target: [], layer: [] }, { of: "blue", target: [], layer: [] }] }).caption).toBe("RB histogram");
    expect(chartWords({ type: "channels", series: [{ of: "brightness", target: [], layer: [] }, { of: "opacity", target: [], layer: [] }] }).caption).toBe("Brightness and opacity histogram");
  });

  it("calls a vignette's aim what is asked, from the middle to the corners", () => {
    const words = chartWords({ type: "profile", of: "opacity", target: [], layer: [], edge: 0.7 });
    expect(words).toMatchObject({ caption: "Opacity from the middle", ends: ["middle", "corner"], target: "asked" });
  });

  it("says what a bar of 0 means where the bars have no line to compare with", () => {
    expect(chartWords({ type: "style", target: [], layer: [], gaps: [0.1] }).note).toBe("0 = same as target");
    expect(chartWords({ type: "layers", names: [], values: [] }).note).toBe("since the anchor was set");
    expect(chartWords({ type: "spectrum", target: [], layer: [], band: [0, 1] }).note).toBeUndefined();
  });
});

describe("goal chart geometry", () => {
  it("spans both lines with a little room", () => {
    const [lo, hi] = span([[0, 2], [1, 4]]);
    expect(lo).toBeLessThan(0);
    expect(hi).toBeGreaterThan(4);
  });

  it("never divides by nothing", () => {
    const [lo, hi] = span([[1, 1]]);
    expect(hi).toBeGreaterThan(lo);
  });

  it("lays a line across the whole width, high values at the top", () => {
    const pts = linePoints([0, 1], 100, 40, 0, 1, 2);
    expect(pts[0]).toEqual([0, 38]);
    expect(pts[1]).toEqual([100, 2]);
  });
});

// the shape the engine sends, checked here so the protocol type stays honest
const sample: GoalChartData = { type: "spectrum", target: [1], layer: [1], band: [0.1, 0.9] };
void sample;

describe("mirrored histogram", () => {
  it("softens bins without moving their mass", () => {
    const spike = [0, 0, 0, 1, 0, 0, 0];
    const soft = softBins(spike);
    expect(soft.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(soft[3]).toBeLessThan(1);
    expect(soft[2]).toBeGreaterThan(0);
    expect(soft[2]).toBeCloseTo(soft[4]);
  });

  it("scales each shape to its own peak and lays out many points", () => {
    const { up, down } = mirrorShapes([1, 2, 1], [0, 4, 0], 100, 30, 20, 4);
    expect(up.length).toBe(down.length);
    expect(up.length).toBe(9); // four points between each pair of bins
    expect(Math.min(...up.map(([, y]) => y))).toBeCloseTo(10); // the target's peak reaches the top
    expect(Math.max(...down.map(([, y]) => y))).toBeCloseTo(50); // the layer's reaches the bottom
    expect(up[0][0]).toBe(0);
    expect(up.at(-1)![0]).toBeCloseTo(100);
  });

  it("keeps small tones visible beside a big spike", () => {
    const { up } = mirrorShapes([100, 0, 0, 0, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1], 70, 30, 20, 1);
    expect(30 - up[5][1]).toBeGreaterThan(2); // the small hump stands at least 10% high
  });

  it("draws a smooth curve through points", () => {
    expect(smoothPath([[0, 0], [10, 10], [20, 0]])).toMatch(/^M0 0Q/);
  });
});

describe("per-channel histogram", () => {
  const series = (of: string[]) => of.map((c) => ({ of: c as never, target: [1], layer: [1] }));

  it("gives each channel its own panel side by side, the whole width, never overlapping", () => {
    const panels = channelPanels(series(["red", "green", "blue", "opacity"]), 347, 6);
    expect(panels.map((p) => p.of)).toEqual(["red", "green", "blue", "opacity"]);
    expect(panels[0].x).toBe(0);
    expect(panels.at(-1)!.x + panels.at(-1)!.w).toBeCloseTo(347);
    for (let i = 1; i < panels.length; i++) expect(panels[i].x).toBeCloseTo(panels[i - 1].x + panels[i - 1].w + 6);
    expect(new Set(panels.map((p) => Math.round(p.w))).size).toBe(1);
  });

  it("names each panel's channel under it", () => {
    expect(channelPanels(series(["red", "green", "blue", "opacity"]), 347, 6).map((p) => p.label)).toEqual(["red", "green", "blue", "opacity"]);
    expect(channelPanels(series(["brightness", "opacity"]), 347, 6).map((p) => p.label)).toEqual(["brightness", "opacity"]);
  });

  it("keeps each panel's target above its middle line and its layer below", () => {
    const [p] = channelPanels(series(["red", "green"]), 200, 6);
    const { up, down } = mirrorShapes([0, 3, 1, 0], [2, 0, 0, 5], p.w, 26, 23);
    expect(Math.max(...up.map(([, y]) => y))).toBeLessThanOrEqual(26);
    expect(Math.min(...down.map(([, y]) => y))).toBeGreaterThanOrEqual(26);
  });
});
