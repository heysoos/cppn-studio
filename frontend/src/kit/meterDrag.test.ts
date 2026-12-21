// Every meter (the shared Slider: text, Network, Train, brush, colour knobs) follows the pointer
// from the first pixel: a drag moves the knob as far as the pointer moved along the track, with no
// dead zone, and a press on the track line jumps the knob there (docs/ui-style.md, rule 27).
import { describe, expect, it } from "vitest";
import { MeterDrag, ROW_FALLBACK_PX, type Track } from "./meterDrag";

// a meter row 300 px wide at x = 100, its track line along the bottom (y = 130)
const row: Track = { left: 100, width: 300, top: 100, bottom: 130 };
const down = (x: number, y = 110, p0 = 0.5, onValue = false) => new MeterDrag(row, p0, { x, y, onValue });

describe("a meter drag", () => {
  it("moves on the very first pixel", () => {
    const d = down(250);
    expect(d.move(251, false)).toBeCloseTo(0.5 + 1 / 300, 6);
  });

  it("keeps the knob under the pointer: the track's own width, not a fixed travel", () => {
    // the text Size meter used to need 1500 px for the whole range, so the knob crawled behind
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
