import { describe, expect, it } from "vitest";
import { LAYER_FRAGMENT, SOURCE_FRAGMENT } from "./shaders";

// A layer's pictures hold straight colours, and a see-through pixel's colour is black. Smoothed as they
// are, that black shows as a dark ring round every hard edge: they are read with `smoothed`, which weighs colours by alpha.
describe("pictures with see-through parts are smoothed by alpha", () => {
  for (const [name, source] of [["layer", LAYER_FRAGMENT], ["source", SOURCE_FRAGMENT]] as const) {
    it(`the ${name} shader never reads one as it is, but a layer already premultiplied by its effects`, () => {
      const raw = source.split("\n").filter((line) => /texture\((uLayer|uWhole|uPendOver),/.test(line));
      expect(raw.every((line) => line.includes("vec4 fx ="))).toBe(true);
      expect(source).toContain("smoothed(uLayer,");
    });
  }
});
