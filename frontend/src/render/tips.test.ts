import { describe, expect, it } from "vitest";
import fixture from "../../../tests/fixtures/strokes.json";
import { Stamper, TIP_NAMES, TIP_PRESETS, hash32, stampCoverage, type TipName } from "./tips";

// The engine's coverage for every preset tip, on the same stroke (tests/test_tips.py writes it).
const { width, height, radius, seed, points } = fixture as unknown as { width: number; height: number; radius: number; seed: number; points: [number, number][] };
const engine = fixture.coverage as Record<string, number[]>;

it("says only what was touched since it was last asked", () => {
  const s = new Stamper(200, 40, 5, TIP_PRESETS.hard.tip, 1, 1, [10, 20]);
  s.lineTo(150, 20);
  s.takeFresh();
  s.lineTo(160, 20);
  const { x0, x1 } = s.takeFresh()!;
  expect([x0 > 130, x1 < 180]).toEqual([true, true]);
});

describe("brush tips, as the engine stamps them", () => {
  it("has the engine's presets", () => {
    expect(Object.fromEntries(TIP_NAMES.map((n) => [n, TIP_PRESETS[n]]))).toEqual(fixture.presets);
  });

  it("draws the same random numbers as the engine", () => {
    // the values tips.hash32 gives in the engine
    expect(hash32(3, 1, 2)).toBe(465154186);
    expect(hash32(-1, 5, 7)).toBe(1733281242);
    expect(hash32(4294967295, 5, 7)).toBe(1733281242);
  });

  for (const name of Object.keys(fixture.presets) as TipName[]) {
    it(`previews the ${name} tip as the engine paints it`, () => {
      const { tip, flow } = TIP_PRESETS[name];
      const mine = stampCoverage(width, height, points, radius, tip, flow, seed);
      let worst = 0;
      let total = 0;
      for (let i = 0; i < mine.length; i++) {
        const diff = Math.abs(Math.round(mine[i] * 255) - engine[name][i]);
        worst = Math.max(worst, diff);
        total += diff;
      }
      expect(worst).toBeLessThanOrEqual(2);
      expect(total / mine.length).toBeLessThan(0.05);
    });
  }

  it("stamps a stroke point by point as it is drawn, the same as all at once", () => {
    for (const name of TIP_NAMES) {
      const { tip, flow } = TIP_PRESETS[name];
      const s = new Stamper(width, height, radius, tip, flow, seed, points[0]);
      for (const p of points.slice(1)) s.lineTo(p[0], p[1]);
      s.finish();
      const whole = stampCoverage(width, height, points, radius, tip, flow, seed);
      for (let i = 0; i < whole.length; i++) expect(s.at(i)).toBeCloseTo(whole[i], 6);
    }
  });
});
