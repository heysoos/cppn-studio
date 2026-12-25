// The canvas box: what a drag lands on with each key held, and that it never gives a size that is none.
import { describe, expect, it } from "vitest";
import { drag, handleAt, HANDLES, INSIDE, LEAST, type Mods, type Rect } from "./box";
import { land, NAMED, nameOf, ratioOf, stepAt } from "./sizes";

const free: Mods = { keep: false, centre: false, snap: false };
const snap: Mods = { ...free, snap: true };
const inches = { unit: "in" as const, per: 300, scale: 0.06 }; // 18 screen pixels an inch
const poster: Rect = { x: 0, y: 0, w: 18 * 300, h: 24 * 300 };
const corner = 2;
const right = 5;
const size = (r: Rect) => [r.w / 300, r.h / 300];

describe("a drag of the canvas box", () => {
  it("is free with nothing held, in whole pixels", () => {
    const { rect, on } = drag(poster, corner, 700.4, 333.3, free, inches);
    expect(rect).toEqual({ x: 0, y: 0, w: 6100, h: 7533 });
    expect(on!.on).toBe("free");
  });

  it("keeps the proportions with Shift, smoothly", () => {
    const widths = [100, 200, 300, 400].map((d) => drag(poster, corner, d, d, { ...free, keep: true }, inches).rect);
    for (const r of widths) expect(r.w / r.h).toBeCloseTo(0.75, 3);
    expect(new Set(widths.map((r) => r.w)).size).toBe(4);
  });

  it("snaps to a named size, a common shape, then whole steps", () => {
    const at = (w: number, h: number) => drag(poster, corner, (w - 18) * 300, (h - 24) * 300, snap, inches);
    expect(size(at(24.4, 35.6).rect)).toEqual([24, 36]);
    expect(at(24.4, 35.6).on).toMatchObject({ on: "size", name: "24 × 36 poster" });
    expect(size(at(21.2, 28.1).rect)).toEqual([21, 28]);
    expect(at(21.2, 28.1).on).toMatchObject({ on: "shape", ratio: [3, 4] });
    expect(size(at(21.1, 25.2).rect)).toEqual([21, 25]);
    expect(at(21.1, 25.2).on!.on).toBe("grid");
  });

  it("with both, keeps the proportions on clean sizes", () => {
    expect(size(drag(poster, corner, 900, 1100, { ...snap, keep: true }, inches).rect)).toEqual([21, 28]);
    const odd = { x: 0, y: 0, w: 5000, h: 7100 };
    const r = drag(odd, corner, 900, 1100, { ...snap, keep: true }, inches).rect;
    expect(r.w / r.h).toBeCloseTo(5000 / 7100, 3);
  });

  it("moves only the side dragged, from the middle with Alt", () => {
    expect(drag(poster, right, 1830, 999, snap, inches).rect).toEqual({ x: 0, y: 0, w: 7200, h: 7200 });
    expect(drag(poster, 7, -300, 0, free, inches).rect).toEqual({ x: -300, y: 0, w: 5700, h: 7200 });
    expect(drag(poster, right, 300, 0, { ...free, centre: true }, inches).rect).toEqual({ x: -300, y: 0, w: 6000, h: 7200 });
    expect(drag(poster, corner, 900, 1800, { ...snap, centre: true }, inches).rect).toEqual({ x: -900, y: -1800, w: 7200, h: 10800 });
  });

  it("slides from the inside, one way with Shift, by whole steps when snapping", () => {
    expect(drag(poster, INSIDE, 100, -40, free, inches).rect).toEqual({ ...poster, x: 100, y: -40 });
    expect(drag(poster, INSIDE, 100, -40, { ...free, keep: true }, inches).rect).toEqual({ ...poster, x: 100, y: 0 });
    expect(drag(poster, INSIDE, 340, -40, snap, inches).rect).toEqual({ ...poster, x: 300, y: 0 });
  });

  it("gives a whole size of at least the least, from any handle, canvas and drag", () => {
    for (const from of [{ x: 0, y: 0, w: 20, h: 9 }, { x: 0, y: 0, w: 40000, h: 30000 }, poster])
      for (let handle = 0; handle < HANDLES.length; handle++)
        for (const d of [-1e6, -50, 0, 50, 1e5])
          for (const keep of [false, true])
            for (const centre of [false, true])
              for (const on of [false, true])
                for (const unit of ["in", "px"] as const) {
                  const { rect } = drag(from, handle, d, d, { keep, centre, snap: on }, { unit, per: unit === "in" ? 300 : 1, scale: 500 / Math.max(from.w, from.h) });
                  for (const v of Object.values(rect)) expect(Number.isInteger(v)).toBe(true);
                  expect(Math.min(rect.w, rect.h)).toBeGreaterThanOrEqual(Math.min(LEAST, from.h));
                }
  });

  it("finds the handle at a point", () => {
    expect(handleAt(poster, 5390, 7190, 50)).toBe(corner);
    expect(handleAt(poster, 2000, 3000, 50)).toBe(-1);
    expect(handleAt(poster, 5000, 3700)).toBe(right);
  });
});

describe("the good sizes", () => {
  it("come both ways up, each with its own name", () => {
    expect(nameOf(36, 24, "in", 300)).toBe("36 × 24 poster");
    expect(nameOf(2480 / 300, 3508 / 300, "in", 300)).toBe("A4"); // to the pixel
    expect(nameOf(1080, 1920, "px", 1)).toBe("Full HD");
    expect(new Set(NAMED.in.map((z) => `${z.w}x${z.h}`)).size).toBe(NAMED.in.length);
    expect(ratioOf(1920, 1080)).toEqual([16, 9]);
  });

  it("have a grid whose lines never crowd", () => {
    expect(stepAt("in", 18)).toBe(1);
    expect(stepAt("in", 4)).toBe(6);
    expect(stepAt("px", 0.2)).toBe(64);
  });

  it("are screen sizes in pixels", () => {
    const pull = { dir: [1, 1] as const, from: { w: 1920, h: 1080 }, keep: false, unit: "px" as const, scale: 0.3, reach: 0.3 };
    expect(land(2580, 1430, pull)).toMatchObject({ w: 2560, h: 1440, name: "QHD" });
  });
});
