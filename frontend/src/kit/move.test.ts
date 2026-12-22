import { describe, expect, it } from "vitest";
import { clampOffset, fitOffset, isHandleTarget } from "./move";

const base = { left: 300, top: 200, width: 400 }; // where the window sits with no offset
const view = { width: 1000, height: 800 };

describe("clampOffset", () => {
  it("leaves a move that stays on screen alone", () => {
    expect(clampOffset(50, -40, base, view)).toEqual({ x: 50, y: -40 });
  });
  it("keeps the title bar on screen at the top", () => {
    expect(clampOffset(0, -500, base, view).y).toBe(-200);
  });
  it("keeps a strip of the title bar on screen at the bottom", () => {
    expect(clampOffset(0, 900, base, view).y).toBe(800 - 40 - 200);
  });
  it("keeps a strip of the window on screen at each side", () => {
    expect(clampOffset(-2000, 0, base, view).x).toBe(80 - 400 - 300);
    expect(clampOffset(2000, 0, base, view).x).toBe(1000 - 80 - 300);
  });
});

describe("isHandleTarget", () => {
  // A stand-in for an element: `inside` names the controls it sits in.
  const el = (inside: string[]) => ({ closest: (sel: string) => (sel.split(",").some((s) => inside.includes(s.trim())) ? {} : null) });
  it("drags from the bar but not from its buttons and fields", () => {
    expect(isHandleTarget(el([]))).toBe(true);
    expect(isHandleTarget(el(["button"]))).toBe(false);
    expect(isHandleTarget(el(["input"]))).toBe(false);
    expect(isHandleTarget(el(["label"]))).toBe(false);
    expect(isHandleTarget(null)).toBe(false);
  });
});

describe("fitOffset: where a window opens again", () => {
  const box = { ...base, height: 300 };
  it("leaves a window that is all on screen where it was", () => {
    expect(fitOffset(100, -50, box, view)).toEqual({ x: 100, y: -50 });
  });
  it("brings back one left partly outside, whole", () => {
    expect(fitOffset(620, 560, box, view)).toEqual({ x: 1000 - 400 - 300, y: 800 - 300 - 200 });
    expect(fitOffset(-620, -10, box, view)).toEqual({ x: -300, y: -10 });
  });
  it("shows the title bar of one larger than the screen", () => {
    expect(fitOffset(50, 50, { left: 0, top: 0, width: 1200, height: 900 }, view)).toEqual({ x: 0, y: 0 });
  });
});
