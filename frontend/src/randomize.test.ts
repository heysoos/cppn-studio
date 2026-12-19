import { describe, expect, it } from "vitest";
import { MAX_LAYERS, MAX_WIDTH, WEIGHT_BUDGET, paramCount, randomWidths } from "./randomize";

describe("randomize", () => {
  const rng = (seed: number) => () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  it("rolls 1 to 8 layers that fit the weight budget", () => {
    for (let s = 1; s <= 40; s++) {
      const widths = randomWidths(3, 16, new Map(), rng(s));
      expect(widths.length).toBeGreaterThanOrEqual(1);
      expect(widths.length).toBeLessThanOrEqual(MAX_LAYERS);
      expect(widths.every((w) => Number.isInteger(w) && w >= 8 && w <= MAX_WIDTH)).toBe(true);
      expect(paramCount(widths, 3, 16)).toBeLessThanOrEqual(WEIGHT_BUDGET);
    }
  });

  it("keeps locked layers exactly where they are", () => {
    for (let s = 1; s <= 20; s++) {
      const widths = randomWidths(3, 16, new Map([[0, 400], [3, 7]]), rng(s));
      expect(widths.length).toBeGreaterThanOrEqual(4);
      expect(widths[0]).toBe(400);
      expect(widths[3]).toBe(7);
    }
  });

  it("counts weights the way the engine builds them", () => {
    // (inputs + latent) into the first layer, hidden layers with biases, readout without
    expect(paramCount([512, 64, 3], 3, 16)).toBe(19 * 512 + 513 * 64 + 65 * 3 + 3 * 3);
  });
});
