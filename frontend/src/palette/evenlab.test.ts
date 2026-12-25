import { describe, expect, it } from "vitest";
import { hexToRgb, rgbToHex, toLinear } from "./colour";
import { evenlabToLch, evenlabToRgb, followLsh, hexToLsh, lshStrip, lshToHex, rgbToEvenlab, type LSH } from "./evenlab";
import { sample } from "./palette";

const luminance = (hex: string) => {
  const [r, g, b] = hexToRgb(hex).map(toLinear);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const GRID = [0, 51, 128, 204, 255].flatMap((r, _, a) => a.flatMap((g) => a.map((b) => rgbToHex([r / 255, g / 255, b / 255]))));

describe("Evenlab", () => {
  it("agrees with its author's numbers for #d92b4b: L .482, C .36, hue 19.8", () => {
    const [L, C, h] = evenlabToLch(rgbToEvenlab(hexToRgb("#d92b4b")));
    expect(L).toBeCloseTo(0.482, 3);
    expect(C).toBeCloseTo(0.36, 2);
    expect(h).toBeCloseTo(19.8, 1);
    expect(Math.round(hexToLsh("#d92b4b")[1] * 100)).toBe(93);
  });
  it("goes there and back for every kind of colour, as sliders too", () => {
    for (const hex of GRID) {
      expect(rgbToHex(evenlabToRgb(rgbToEvenlab(hexToRgb(hex))))).toBe(hex);
      expect(lshToHex(hexToLsh(hex))).toBe(hex);
    }
  });
  it("keeps the contrast while the hue turns", () => {
    const Y = Array.from({ length: 36 }, (_, i) => luminance(lshToHex([0.5, 0.9, i * 10])));
    expect(Math.max(...Y) - Math.min(...Y)).toBeLessThan(0.006); // rounding to 8 bits
  });
  it("mixes a palette its own way, through its stops", () => {
    const pal = { stops: [[0, "#ff0000"], [1, "#0000ff"]] as [number, string][], loop: false, space: "evenlab" as const };
    expect([sample(pal, 0), sample(pal, 1)].map(rgbToHex)).toEqual(["#ff0000", "#0000ff"]);
    expect(rgbToHex(sample(pal, 0.5))).not.toBe(rgbToHex(sample({ ...pal, space: "oklab" }, 0.5)));
  });
});

describe("the Evenlab sliders", () => {
  it("keep the values chosen while they make the colour, the hue through greys, and saturation through black and white", () => {
    const kept: LSH = [0.5, 0.4, 200];
    expect(followLsh(kept, lshToHex(kept))).toBe(kept);
    expect(followLsh(kept, "#808080").slice(1)).toEqual([0, 200]);
    for (const end of ["#000000", "#ffffff"]) expect(followLsh(kept, end).slice(1)).toEqual([0.4, 200]);
    expect(followLsh(kept, "#d92b4b")[2]).toBeCloseTo(19.8, 1);
  });
  it("show what each value gives", () => {
    const strip = lshStrip([0.5, 1, 20], 0);
    expect(strip).toContain("#000000");
    expect(strip).toContain("#ffffff");
    expect(lshStrip([0.5, 1, 20], 1)).toContain(lshToHex([0.5, 0, 20]));
  });
});
