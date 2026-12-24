import { describe, expect, it } from "vitest";
import { areaShapes, channelPanels, chartsOf, chartWords, readingAt, share, mirrorShapes, smoothPath, softBins, span, type GoalChartData } from "./goalChart";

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
    const both = (["red", "green", "blue", "edges", "opacity"] as const).map((of) => ({ of, target: [], layer: [] }));
    expect(chartWords({ type: "channels", series: both }).caption).toBe("Histograms"); // one line at the narrowest panel; each is named under it
    expect(chartWords({ type: "channels", series: [{ of: "brightness", target: [], layer: [] }, { of: "opacity", target: [], layer: [] }] }).caption).toBe("Brightness and opacity histogram");
  });

  it("calls a vignette's aim what is asked, from the middle to the corners", () => {
    const words = chartWords({ type: "profile", of: "opacity", target: [], layer: [], edge: 0.7 });
    expect(words).toMatchObject({ caption: "Opacity profile", ends: ["middle", "corner"], target: "asked" });
  });

  it("says what a bar of 0 means where the bars have no line to compare with", () => {
    expect(chartWords({ type: "style", target: [], layer: [], gaps: [0.1] }).note).toBe("0 same, 1 far");
    expect(chartWords({ type: "layers", names: [], values: [] }).note).toBe("no change yet");
    expect(chartWords({ type: "layers", names: ["Layer 1", "Out"], values: [0.034, 0.01] }).note).toBe("up to 3.4%");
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
});

describe("the charts on a card", () => {
  const tone = (of: "red" | "green" | "brightness") => ({ of, target: [1], layer: [1] });
  it("puts a histogram before what the method compares", () => {
    const spectrum = { type: "spectrum", target: [1], layer: [1], band: [0, 1] } as const;
    expect(chartsOf({ ...spectrum, band: [0, 1], target: [1], layer: [1], tones: [tone("brightness")] }).map((c) => c.type)).toEqual(["histogram", "spectrum"]);
    expect(chartsOf({ type: "style", target: [], layer: [], gaps: null, tones: [tone("red"), tone("green")] }).map((c) => c.type)).toEqual(["channels", "style"]);
    expect(chartsOf({ type: "layers", names: [], values: [], weights: { target: [1], layer: [1], reach: 1 } }).map((c) => c.type)).toEqual(["weights", "layers"]);
    expect(chartsOf({ ...spectrum, band: [0, 1], target: [1], layer: [1], tones: [] }).map((c) => c.type)).toEqual(["spectrum"]); // a falloff has no picture
  });
});

describe("reading a chart at the pointer", () => {
  it("gives a histogram's level and both shares", () => {
    const c = { type: "histogram", of: "red", target: [0.5, 0.5, 0.5, 0.5], layer: [0.25, 0.25, 0.25, 0.25] } as const; // level: the blur leaves it be
    expect(readingAt({ ...c, target: [...c.target], layer: [...c.layer] }, 0)).toMatchObject({ index: 0, at: "0.13", target: "50%", layer: "25%" });
    expect(readingAt({ ...c, target: [...c.target], layer: [...c.layer] }, 2)!.index).toBe(3); // past the end stays on it
  });
  it("gives a spectrum's place as Coarsest and Finest count it, in decibels", () => {
    expect(readingAt({ type: "spectrum", target: [Math.LN10, 0, -Math.LN10], layer: [0, 0, 0], band: [0, 1] }, 0.5)).toMatchObject({ at: "50%", target: "+0 dB" });
    expect(readingAt({ type: "spectrum", target: [Math.LN10, 0, -Math.LN10], layer: [0, 0, 0], band: [0, 1] }, 1)).toMatchObject({ at: "100%", target: "−10 dB" });
  });
  it("names the bar under the pointer", () => {
    expect(readingAt({ type: "layers", names: ["Layer 1", "Out"], values: [0.02, 0.5] }, 0.6)).toMatchObject({ at: "Out", layer: "50%" });
    expect(readingAt({ type: "style", target: [], layer: [], gaps: [0, 0.25, 0, 0, 0] }, 0.3)).toMatchObject({ at: "Fine", layer: "0.25" });
    expect(readingAt({ type: "style", target: [], layer: [], gaps: null }, 0.3)).toBeNull();
  });
  it("gives a weight's value on an axis with zero in the middle", () => {
    const c = { type: "weights", target: [0.5, 0.5], layer: [0, 1], reach: 2 } as const;
    expect(readingAt({ ...c, target: [...c.target], layer: [...c.layer] }, 0)!.at).toBe("−1.0");
    expect(readingAt({ ...c, target: [...c.target], layer: [...c.layer] }, 1)!.at).toBe("1.0");
  });
  it("reads the curve that is drawn, which the blur lifts beside a spike", () => {
    const spike = [0, 0, 0, 1, 0, 0, 0, 0];
    const c = { type: "histogram", of: "red", target: spike, layer: spike } as const;
    const { up } = mirrorShapes(spike, spike, 100, 50, 40);
    for (let i = 0; i < 8; i++) {
      const height = 50 - up[i * 4][1]; // four points a bin
      const read = readingAt({ ...c, target: [...spike], layer: [...spike] }, i / 7)!.target;
      expect(read === "0.0%", `bin ${i}: ${read}, ${height} px high`).toBe(height === 0);
    }
    const weights = readingAt({ type: "weights", target: spike, layer: spike, reach: 1 }, 2 / 7)!;
    expect(weights.target).not.toBe("0.0%");
  });
  it("never rounds a small share to nothing", () => {
    expect([share(0), share(0.0001), share(0.031), share(0.5)]).toEqual(["0.0%", "<0.1%", "3.1%", "50%"]);
  });
});

describe("two lines as areas", () => {
  it("draws both on one scale from the middle line", () => {
    const { up, down } = areaShapes([0, 1], [0, 0.5], 100, 30, 20, 0, 1);
    expect(up).toEqual([[0, 30], [100, 10]]);
    expect(down).toEqual([[0, 30], [100, 40]]);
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
