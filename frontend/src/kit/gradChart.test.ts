import { describe, expect, it } from "vitest";
import { gradWindow, powerOfTen, widen, type GradHistogram } from "./gradChart";

const hist = (before: number[], after = before, clip = false): GradHistogram => ({ lo: -10, perDecade: 4, before, after, clipped: 0, clip, step: 1 });
const at = (bins: Record<number, number>) => Array.from({ length: 56 }, (_, i) => bins[i] ?? 0);

describe("gradient histogram window", () => {
  it("shows whole decades around where the gradients are, at least four", () => {
    // all of it in 1e-3 .. 1e-2.75 (bar 28)
    const w = gradWindow(hist(at({ 28: 1 })));
    expect(w.from % 4).toBe(0);
    expect(w.to % 4).toBe(0);
    expect(w.to - w.from).toBe(16);
    expect(w.from <= 28 && 28 < w.to).toBe(true);
  });

  it("covers both before and after clipping", () => {
    const w = gradWindow(hist(at({ 32: 1 }), at({ 4: 1 }), true));
    expect(w.from).toBeLessThanOrEqual(4);
    expect(w.to).toBeGreaterThan(32);
  });

  it("leaves out a few stray values", () => {
    const w = gradWindow(hist(at({ 28: 0.9995, 0: 0.0005 })));
    expect(w.from).toBeGreaterThan(0);
  });

  it("keeps a sensible window when there is nothing yet", () => {
    const w = gradWindow(hist(at({})));
    expect(w.to - w.from).toBe(16);
  });

  it("only ever widens while the same run goes on", () => {
    expect(widen({ from: 8, to: 24 }, { from: 12, to: 32 })).toEqual({ from: 8, to: 32 });
    expect(widen(null, { from: 12, to: 32 })).toEqual({ from: 12, to: 32 });
  });
});

describe("powers of ten", () => {
  it("writes the exponent raised", () => {
    expect(powerOfTen(-8)).toBe("10⁻⁸");
    expect(powerOfTen(0)).toBe("10⁰");
    expect(powerOfTen(2)).toBe("10²");
    expect(powerOfTen(-10)).toBe("10⁻¹⁰");
  });
});
