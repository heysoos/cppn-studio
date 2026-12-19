// Small pictures redraw only when what they show changed, at most once a frame each.
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Effect } from "../protocol";
import { drawOwnLook, lookKey, type Look, type RawPicture } from "./ownLook";

// no GPU here: "running" a stack writes its length into the colour channels
vi.mock("../effects/offscreen", () => ({
  runEffects: (px: Uint8ClampedArray, _w: number, _h: number, stack: Effect[]) => Uint8ClampedArray.from(px, (v, i) => (i % 4 === 3 ? v : stack.length)),
}));

const fx = (id: string, radius = 0.02, enabled = true): Effect => ({ id, kind: "blur", enabled, params: { radius } });
const look = (effects: Effect[], tx = 0): Look => ({ effects, effects_on: true, transform: { tx, ty: 0, scale_x: 1, scale_y: 1, rotation: 0 } });

describe("a step picture's key", () => {
  const before = look([fx("a"), fx("b"), fx("c")]);
  const after = look([fx("a"), fx("b"), fx("c", 0.05)]); // the third step's setting changed

  it("does not change for the steps before the edited one", () => {
    expect(lookKey(after, 0)).toBe(lookKey(before, 0));
    expect(lookKey(after, 2)).toBe(lookKey(before, 2));
  });

  it("changes for the edited step and the whole stack", () => {
    expect(lookKey(after, 3)).not.toBe(lookKey(before, 3));
    expect(lookKey(after)).not.toBe(lookKey(before));
  });

  it("follows the placement only when the picture does not carry its own", () => {
    const moved = look(before.effects, 0.5);
    expect(lookKey(moved, Infinity, true)).toBe(lookKey(before, Infinity, true));
    expect(lookKey(moved)).not.toBe(lookKey(before));
  });

  it("switching a step off changes the pictures after it, not before", () => {
    const off = look([fx("a"), fx("b", 0.02, false), fx("c")]);
    expect(lookKey(off, 1)).toBe(lookKey(before, 1));
    expect(lookKey(off, 2)).not.toBe(lookKey(before, 2));
  });
});

describe("drawOwnLook", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("draws each picture at most once a frame, with the latest look", () => {
    const frames: (() => void)[] = [];
    vi.stubGlobal("requestAnimationFrame", (f: () => void) => frames.push(f));
    vi.stubGlobal("ImageData", class { constructor(readonly data: Uint8ClampedArray, readonly width: number, readonly height: number) {} });
    const drawn: Uint8ClampedArray[] = [];
    const canvas = { width: 0, height: 0, getContext: () => ({ putImageData: (img: { data: Uint8ClampedArray }) => drawn.push(img.data) }) } as unknown as HTMLCanvasElement;
    const raw: RawPicture = { pixels: new Uint8ClampedArray([200, 100, 0, 255]), width: 1, height: 1 };
    drawOwnLook(canvas, raw, look([]));
    drawOwnLook(canvas, raw, look([fx("a")]));
    drawOwnLook(canvas, raw, look([fx("a"), fx("b")]));
    expect(drawn).toEqual([]);
    expect(frames.length).toBe(1);
    frames.shift()!();
    expect(drawn.length).toBe(1);
    expect([...drawn[0]]).toEqual([2, 2, 2, 255]); // the last look asked for
  });
});
