// The dense type settings are labelled with icons, grouped in rows (style rule 21).
import { describe, expect, it } from "vitest";
import { CHAR_ROWS, CHAR_SETTINGS } from "./charSettings";

describe("the character settings", () => {
  it("give every dense setting an icon and a short name for its help", () => {
    for (const key of ["size", "leading", "tracking", "hscale", "vscale", "baseline", "kerning", "caps", "stroke_width"] as const) {
      expect(CHAR_SETTINGS[key].icon, key).toBeTruthy();
      expect(CHAR_SETTINGS[key].label.length, key).toBeLessThanOrEqual(14);
    }
  });
  it("group them in rows of two, as Photoshop's Character panel does", () => {
    expect(CHAR_ROWS.every((row) => row.length === 2)).toBe(true);
    expect(CHAR_ROWS.flat().sort()).toEqual(["baseline", "hscale", "leading", "size", "stroke_width", "tracking", "vscale", "kerning"].sort());
  });
});
