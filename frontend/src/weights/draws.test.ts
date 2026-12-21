import { describe, expect, it } from "vitest";
import { chainShapes, histRange, niceStep, paramShort, sampleParams, paramTotal, rulerMax, sampleWeights, spread } from "./draws";

const net = { widths: [16, 16], inputs: ["x", "y", "r"], image_inputs: [], z_dim: 2, fourier: false, fourier_dim: 8, output: "rgb" as const, alpha: false, seed: 3 };

describe("weight draws", () => {
  it("counts weights and biases as the engine's chain has them", () => {
    // tanh: no bias into the first layer or the readout
    expect(paramTotal({ ...net, activation: "tanh" })).toBe(16 * 5 + (16 * 16 + 16) + 3 * 16);
    expect(paramTotal({ ...net, activation: "tanh", fourier: true })).toBe(16 * 18 + (16 * 16 + 16) + 3 * 16);
    // sine and filters: a bias on every layer
    expect(paramTotal({ ...net, activation: "sine", fourier: true })).toBe(16 * 5 + 16 + (16 * 16 + 16) + 3 * 16 + 3);
  });

  it("samples the biases too, so a dragged histogram counts what the drawn one does", () => {
    const tanh = { ...net, activation: "tanh" };
    const p = sampleParams(tanh, { init: "normal", init_weight: 2, init_bias: 1.5 });
    expect(p.length).toBe(paramTotal(tanh));
    const biases = p.slice(-16 - 3 * 16, -3 * 16); // the hidden layer's biases sit after its weights
    expect(spread(biases)).toBeGreaterThan(0.7);
    expect(Array.from(sampleParams(tanh, { init: "xavier" }).slice(-16 - 3 * 16, -3 * 16))).toEqual(new Array(16).fill(0));
  });

  it("says a count short, as the network diagram shows it", () => {
    expect(paramShort(400)).toBe("400 params");
    expect(paramShort(11_136)).toBe("11.1k params");
  });

  it("lays out the chain as the engine does: inputs and latent, the hidden layers, the readout", () => {
    expect(chainShapes(net)).toEqual([
      { rows: 16, cols: 5 },
      { rows: 16, cols: 16 },
      { rows: 3, cols: 16 },
    ]);
    expect(chainShapes({ ...net, fourier: true })[0]).toEqual({ rows: 16, cols: 18 });
    expect(chainShapes({ ...net, output: "oklab", alpha: true }).at(-1)).toEqual({ rows: 4, cols: 16 });
    expect(chainShapes({ ...net, output: "mono", alpha: true }).at(-1)).toEqual({ rows: 2, cols: 16 });
  });

  it("draws as many weights as the network has, the same for the same seed", () => {
    const a = sampleWeights(net, { init: "normal", init_weight: 2 });
    expect(a.length).toBe(16 * 5 + 16 * 16 + 3 * 16);
    expect(Array.from(sampleWeights(net, { init: "normal", init_weight: 2 }))).toEqual(Array.from(a));
  });

  it("spreads each weight σw / √(inputs): a wider pad, wider weights", () => {
    const narrow = spread(sampleWeights({ ...net, widths: [64, 64] }, { init: "normal", init_weight: 1 }));
    const wide = spread(sampleWeights({ ...net, widths: [64, 64] }, { init: "normal", init_weight: 4 }));
    expect(wide / narrow).toBeGreaterThan(3.5);
    expect(wide / narrow).toBeLessThan(4.5);
  });

  it("keeps sparse rows to k non-zero inputs", () => {
    const w = sampleWeights({ ...net, widths: [8] }, { init: "sparse", init_k: 2 });
    const first = Array.from(w.slice(0, 8 * 5));
    expect(first.filter((v) => v !== 0).length).toBe(8 * 2);
  });

  it("puts nice ticks and a ruler at least as long as any draw", () => {
    expect(niceStep(3.2)).toBe(1);
    expect(niceStep(0.9)).toBe(0.5);
    expect(histRange([0.1, -0.2, 0.3])).toBeCloseTo(0.5 * 1.05);
    const r = rulerMax(net);
    expect(r % 5).toBe(0);
    expect(r).toBeGreaterThanOrEqual(histRange(Array.from(sampleWeights(net, { init: "normal", init_weight: 16 }))));
  });
});

describe("draw glyphs", () => {
  it("brings scalable draws to unit spread and keeps the fixed ones' own", async () => {
    const { glyphSample } = await import("./draws");
    expect(spread(glyphSample("normal"))).toBeCloseTo(1, 1);
    expect(spread(glyphSample("kaiming"))).toBeGreaterThan(1.4);
    expect(glyphSample("sparse").filter((v) => v === 0).length).toBeGreaterThan(glyphSample("sparse").length / 2);
  });
});

describe("sign colours", () => {
  it("each view has its own pair of theme colours", async () => {
    const { signColours } = await import("./draws");
    expect(signColours("w")).toEqual(["--c-wpos", "--c-wneg"]);
    expect(signColours("d")).toEqual(["--c-dpos", "--c-dneg"]);
    expect(signColours("g")).toEqual(["--c-gpos", "--c-gneg"]);
    expect(new Set(["w", "d", "g"].flatMap((m) => signColours(m as "w")))).toHaveProperty("size", 6);
  });
});

describe("histRange", () => {
  it("is the 99th percentile of the sizes, as a sort finds it", () => {
    let seed = 7;
    const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
    for (const n of [1, 2, 3, 10, 101, 5000, 86591]) {
      const v = Float32Array.from({ length: n }, () => rand() * 9);
      const sorted = Float32Array.from(v, Math.abs).sort();
      const want = Math.max(0.5, sorted[Math.min(n - 1, Math.floor(n * 0.99))]) * 1.05;
      expect(histRange(v)).toBeCloseTo(want, 5);
    }
    expect(histRange([])).toBeCloseTo(0.525);
    expect(histRange([3, -3, 3, -3])).toBeCloseTo(3.15);
  });

  it("leaves the values it is given alone", () => {
    const v = new Float32Array([3, -1, 2]);
    histRange(v);
    expect([...v]).toEqual([3, -1, 2]);
  });
});
