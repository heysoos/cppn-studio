// The colour window's picker: a saturation/value square and a hue strip under the pointer, and the
// hue and saturation it keeps while the colour passes through grey or black.
import { describe, expect, it } from "vitest";
import { followHsv, hueAt, hueStripCss, svAt, svSquareCss } from "./picker";
import { hsvToHex } from "./colour";

const box = { left: 10, top: 20, width: 200, height: 100 };

describe("the saturation/value square", () => {
  it("is saturation across and value up", () => {
    expect(svAt(box, 10, 20)).toEqual([0, 1]);
    expect(svAt(box, 210, 120)).toEqual([1, 0]);
    const [s, v] = svAt(box, 110, 45);
    expect(s).toBeCloseTo(0.5, 6);
    expect(v).toBeCloseTo(0.75, 6);
  });
  it("keeps a drag past its edge on the edge", () => {
    expect(svAt(box, -50, 500)).toEqual([0, 0]);
  });
  it("is painted in the hue it shows", () => {
    expect(svSquareCss(120)).toContain(hsvToHex(120, 1, 1));
  });
});

describe("the hue strip", () => {
  it("runs 0 to 360 across", () => {
    expect(hueAt(box, 10)).toBe(0);
    expect(hueAt(box, 110)).toBeCloseTo(180, 6);
    expect(hueAt(box, 999)).toBe(360);
  });
  it("shows the whole wheel", () => {
    const css = hueStripCss();
    for (const h of [0, 60, 120, 180, 240, 300]) expect(css).toContain(hsvToHex(h, 1, 1));
  });
});

describe("the hue and saturation it keeps", () => {
  it("follows a colour with a hue of its own", () => {
    expect(followHsv([0, 0, 0], hsvToHex(200, 0.5, 0.5))[0]).toBeCloseTo(200, -1);
  });
  it("keeps the hue through grey, and hue and saturation through black", () => {
    expect(followHsv([200, 0.4, 0.8], hsvToHex(200, 0, 0.8))).toEqual([200, 0, 0.8]);
    expect(followHsv([200, 0.4, 0.8], "#000000")).toEqual([200, 0.4, 0]);
  });
  it("keeps what it has when the colour is the one it makes", () => {
    const kept: [number, number, number] = [200.3, 0.4, 0.8];
    expect(followHsv(kept, hsvToHex(...kept))).toBe(kept);
  });
});
