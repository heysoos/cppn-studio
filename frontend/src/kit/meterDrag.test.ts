// Every meter (the shared Slider: text, Network, Train, brush, colour knobs) follows the pointer
// from the first pixel: a drag moves the knob as far as the pointer moved along the track, with no
// dead zone, and a press on the track line jumps the knob there (docs/ui-style.md, rule 27).
import { describe, expect, it } from "vitest";
import { MeterDrag, MeterScrub, ROW_FALLBACK_PX, scrubStepFor, type Track } from "./meterDrag";

// a meter row 300 px wide at x = 100, its track line along the bottom (y = 130)
const row: Track = { left: 100, width: 300, top: 100, bottom: 130 };
const down = (x: number, y = 110, p0 = 0.5, onValue = false) => new MeterDrag(row, p0, { x, y, onValue });

describe("a meter drag", () => {
  it("moves on the very first pixel", () => {
    const d = down(250);
    expect(d.move(251, false)).toBeCloseTo(0.5 + 1 / 300, 6);
  });

  it("keeps the knob under the pointer: the track's own width, not a fixed travel", () => {
    // the text Size meter too: the whole range fits the track, so the knob never lags the pointer
    const d = down(250);
    expect(d.move(310, false)).toBeCloseTo(0.7, 6);
    expect(d.move(190, false)).toBeCloseTo(0.3, 6);
  });

  it("stops at the ends and comes back with the pointer, not ahead of it", () => {
    const d = down(250);
    expect(d.move(600, false)).toBe(1);
    expect(d.move(310, false)).toBeCloseTo(0.7, 6);
  });

  it("is finer with Shift, and switching Shift mid-drag does not jump", () => {
    const d = down(250);
    const a = d.move(280, false)!;
    expect(a).toBeCloseTo(0.6, 6);
    const b = d.move(280, true)!;
    expect(b).toBeCloseTo(a, 6);
    const c = d.move(380, true)!;
    expect(c - a).toBeGreaterThan(0);
    expect(c - a).toBeLessThan(100 / 300);
  });

  it("jumps to a press on the track line, then follows from there", () => {
    const d = down(130, 128);
    expect(d.start).toBeCloseTo(0.1, 6);
    expect(d.move(160, false)).toBeCloseTo(0.2, 6);
  });

  it("grabs the knob without a jump when the press is on it", () => {
    const d = down(252, 128);
    expect(d.start).toBeNull();
    expect(d.move(253, false)).toBeCloseTo(0.5 + 1 / 300, 6);
  });

  it("does not jump for a press on the name, above the track", () => {
    expect(down(130, 108).start).toBeNull();
  });

  it("leaves a click on the number to typing until the pointer really moves", () => {
    const d = down(380, 108, 0.5, true);
    expect(d.move(381, false)).toBeNull();
    expect(d.moved).toBe(false);
    expect(d.move(386, false)).toBeCloseTo(0.5 + 6 / 300, 6);
    expect(d.moved).toBe(true);
  });

  it("falls back to a usable width when the row has none yet", () => {
    const d = new MeterDrag({ left: 0, width: 0, top: 0, bottom: 0 }, 0, { x: 0, y: 0, onValue: false });
    expect(d.move(ROW_FALLBACK_PX / 2, false)).toBeCloseTo(0.5, 6);
  });
});

// In the compact bars (brush, Character) a meter scrubs like Photoshop's scrubby labels: the drag is
// relative, a step per pixel from the first pixel, Shift a tenth of that; the knob need not follow.
describe("a scrub drag", () => {
  const lin = (v0: number, onValue = false) => new MeterScrub(v0, () => 1, 0, 1000, { x: 100, onValue });

  it("changes by one step on the very first pixel", () => {
    expect(lin(48).move(101, false)).toBeCloseTo(49, 9);
  });
  it("is relative: the press does not jump, and 30 px is 30 steps", () => {
    const d = lin(48);
    expect(d.move(130, false)).toBeCloseTo(78, 9);
    expect(d.move(90, false)).toBeCloseTo(38, 9);
  });
  it("is a tenth as fast with Shift, without a jump when Shift changes", () => {
    const d = lin(48);
    expect(d.move(110, false)).toBeCloseTo(58, 9);
    expect(d.move(110, true)).toBeCloseTo(58, 9);
    expect(d.move(140, true)).toBeCloseTo(61, 9);
  });
  it("stays in range", () => {
    expect(lin(990).move(200, false)).toBe(1000);
    expect(lin(5).move(0, false)).toBe(0);
  });
  it("leaves a click on the number to typing until the pointer really moves", () => {
    const d = lin(48, true);
    expect(d.move(102, false)).toBeNull();
    expect(d.moved).toBe(false);
    expect(d.move(104, false)).toBeCloseTo(52, 9);
  });
  it("takes a step that grows with the value, so small and big brushes both move", () => {
    const prop = (v0: number) => new MeterScrub(v0, scrubStepFor({ min: 1, max: 5000, log: true, digits: 0, displayScale: 1 }), 1, 5000, { x: 0, onValue: false });
    expect(prop(5).move(1, false)).toBe(6); // at least one shown unit
    const big = prop(3000).move(30, false)!;
    expect(big / 3000).toBeGreaterThan(1.3);
    expect(big / 3000).toBeLessThan(1.8);
    const mid = prop(300).move(1, false)!;
    expect(mid - 300).toBeGreaterThanOrEqual(3);
    expect(mid - 300).toBeLessThanOrEqual(6);
  });
  it("takes a round step for a straight meter, about 150 steps across", () => {
    expect(scrubStepFor({ min: 0, max: 1, log: false, digits: 0, displayScale: 100 })(0.5)).toBeCloseTo(0.01, 9);
    expect(scrubStepFor({ min: -200, max: 1000, log: false, digits: 0, displayScale: 1 })(0)).toBe(10);
  });
});
