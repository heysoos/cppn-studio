import { describe, expect, it } from "vitest";
import { LAYER_FRAGMENT, MARK_FRAGMENT, SOURCE_FRAGMENT } from "./shaders";

// A layer's pictures hold straight colours, and a see-through pixel's colour is black. Smoothed as they
// are, that black shows as a dark ring round every hard edge: they are read with `smoothed`, which weighs colours by alpha.
describe("pictures with see-through parts are smoothed by alpha", () => {
  for (const [name, source] of [["layer", LAYER_FRAGMENT], ["source", SOURCE_FRAGMENT]] as const) {
    it(`the ${name} shader never reads one as it is, but a layer already premultiplied by its effects`, () => {
      const raw = source.split("\n").filter((line) => /texture\((uLayer|uWhole),/.test(line));
      expect(raw.every((line) => line.includes("vec4 fx ="))).toBe(true);
      expect(source).toContain("smoothed(uLayer,");
    });
  }
  it("so does the one that lays a layer's raster out anew with a stroke on it", () => {
    const layers = MARK_FRAGMENT.slice(MARK_FRAGMENT.indexOf("vec4 src =")); // (before it: masks, one channel)
    expect(layers).toContain("smoothed(uFrom,");
    expect(layers).toContain("smoothed(uWhole,");
    expect(layers).not.toMatch(/ texture\(/);
  });
});
