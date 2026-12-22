import { describe, expect, it } from "vitest";
import { fitBox } from "./fitBox";

describe("a picture fitted in a box", () => {
  it("keeps its shape and stays inside, however tall or wide", () => {
    for (const aspect of [0.1, 0.5, 1, 1.5, 10]) {
      const { w, h } = fitBox(aspect, 132, 76);
      expect(w).toBeLessThanOrEqual(132);
      expect(h).toBeLessThanOrEqual(76);
      expect(Math.abs(w - h * aspect)).toBeLessThanOrEqual(Math.max(1, aspect)); // to the pixel
    }
  });
  it("is Image's box on an ordinary canvas", () => expect(fitBox(1.5, 132, 76)).toEqual({ w: 114, h: 76 }));
  it("is never too thin to see", () => expect(fitBox(0.001, 132, 76).w).toBeGreaterThanOrEqual(4));
});
