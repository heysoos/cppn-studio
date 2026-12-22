import { describe, expect, it } from "vitest";
import { hexToHsv, hsvToHex, parseHex, parseHexAlpha, hexToRgb, labToRgb, lchToRgb, rgbToHex, rgbToLab, rgbToLch } from "./colour";
import { appendStops, COSINES, cosineFrom, COSINE_DEFAULT, HARMONIES, harmonyHues, harmonyShown, harmonyStops, HARMONY_DEFAULT, layout, paletteCss, RAMPS, sample, usesSpread } from "./palette";

const close = (a: number[], b: number[], tol = 1e-3) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], -Math.log10(tol)));

describe("colour", () => {
  it("goes to OKLab and back", () => {
    for (const hex of ["#000000", "#ffffff", "#c2410c", "#21918c", "#ff2a6d"]) close(labToRgb(rgbToLab(hexToRgb(hex))), hexToRgb(hex));
  });
  it("white is L 1 and grey has no chroma", () => {
    close(rgbToLab([1, 1, 1]), [1, 0, 0]);
    expect(rgbToLch([0.5, 0.5, 0.5])[1]).toBeLessThan(1e-4);
  });
  it("a colour outside sRGB keeps its hue and lightness", () => {
    const c = lchToRgb(0.7, 0.4, 150); // far too vivid a green
    for (const v of c) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    const [L, , h] = rgbToLch(c);
    expect(L).toBeCloseTo(0.7, 2);
    expect(h).toBeCloseTo(150, 0);
  });
  it("hex round trips", () => expect(rgbToHex(hexToRgb("#5a0a0a"))).toBe("#5a0a0a"));
});

describe("sample", () => {
  const bw = { stops: [[0, "#000000"], [1, "#ffffff"]] as [number, string][], loop: false, space: "rgb" as const };
  it("mixes between stops and clamps outside", () => {
    close(sample(bw, 0.25), [0.25, 0.25, 0.25]);
    close(sample(bw, -3), [0, 0, 0]);
    close(sample(bw, 7), [1, 1, 1]);
  });
  it("loops like the engine: stops squeezed to leave a blend back to the first", () => {
    expect(layout(bw.stops, true).pos).toEqual([0, 0.5, 1]);
    const loop = { ...bw, loop: true };
    close(sample(loop, 0.5), [1, 1, 1]);
    close(sample(loop, 0.75), [0.5, 0.5, 0.5]);
    close(sample(loop, 1.25), sample(loop, 0.25));
    close(sample(loop, -0.25), sample(loop, 0.75));
  });
  it("leaves stops alone when they already leave room", () => {
    expect(layout([[0, "#000000"], [0.5, "#ffffff"]], true).pos).toEqual([0, 0.5, 1]);
  });
  it("mixes in OKLab when asked: the middle of black to white is lighter than in RGB", () => {
    const mid = sample({ ...bw, space: "oklab" }, 0.5)[0];
    expect(mid).toBeGreaterThan(0.3);
    expect(mid).toBeLessThan(0.6);
    expect(Math.abs(mid - 0.5)).toBeGreaterThan(0.01);
  });
  it("draws a CSS gradient", () => expect(paletteCss(bw, 2)).toBe("linear-gradient(90deg, #000000 0.0%, #808080 50.0%, #ffffff 100.0%)"));
});

describe("ways of making stops", () => {
  it("every preset is valid hex, ascending", () => {
    for (const p of [...RAMPS, ...COSINES]) {
      expect(p.stops.length).toBeGreaterThanOrEqual(2);
      p.stops.forEach(([pos, c], i) => {
        expect(c).toMatch(/^#[0-9a-f]{6}$/);
        if (i) expect(pos).toBeGreaterThan(p.stops[i - 1][0]);
      });
    }
  });
  it("cosine palettes join up when they loop", () => {
    for (const p of COSINES) {
      const s = { stops: p.stops, loop: true, space: "rgb" as const };
      close(sample(s, 0.9999), sample(s, 0), 0.1);
    }
    expect(cosineFrom(COSINE_DEFAULT).length).toBeGreaterThanOrEqual(8);
  });
  it("harmony hues", () => {
    expect(harmonyHues("opposite", 30, 30)).toEqual([30, 210]);
    expect(harmonyHues("neighbours", 10, 30)).toEqual([340, 10, 40]);
    expect(harmonyHues("split", 0, 30)).toEqual([0, 150, 210]);
    expect(harmonyHues("square", 0, 0)).toHaveLength(4);
  });
  it("harmony stops: a dark start and light end unless looping", () => {
    const s = harmonyStops(HARMONY_DEFAULT, false);
    expect(s).toHaveLength(4);
    expect(s[0][0]).toBe(0);
    expect(s[3][0]).toBe(1);
    expect(rgbToLab(hexToRgb(s[0][1]))[0]).toBeLessThan(rgbToLab(hexToRgb(s[3][1]))[0]);
    const l = harmonyStops(HARMONY_DEFAULT, true);
    expect(l).toHaveLength(2);
    expect(l[1][0]).toBe(0.5);
  });
});

describe("from image", () => {
  const five: [number, string][] = [[0, "#000000"], [0.25, "#222222"], [0.5, "#444444"], [0.75, "#666666"], [1, "#888888"]];
  it("the first pick keeps the palette and adds one stop at the end", () => {
    const s = appendStops(five, ["#ff0000"]);
    expect(s).toHaveLength(6);
    expect(s.map((x) => x[1])).toEqual([...five.map((x) => x[1]), "#ff0000"]);
    expect(s.map((x) => x[0])).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => expect.closeTo(v, 9)));
  });
  it("each later pick adds one more, keeping the order picked", () => {
    const s = appendStops(five, ["#ff0000", "#00ff00"]);
    expect(s.map((x) => x[1]).slice(-2)).toEqual(["#ff0000", "#00ff00"]);
    expect(s[s.length - 1][0]).toBe(1);
    expect(s[0][0]).toBe(0);
  });
  it("keeps uneven stops in proportion", () => {
    const s = appendStops([[0, "#000000"], [0.3, "#111111"], [1, "#222222"]], ["#ffffff"]);
    expect(s.map((x) => x[0])).toEqual([0, 0.3 * (2 / 3), 2 / 3, 1].map((v) => expect.closeTo(v, 9)));
  });
  it("no picks is the palette as it was", () => expect(appendStops(five, [])).toEqual(five));
});

describe("harmony", () => {
  it("only Neighbours and Split use Spread", () => {
    expect(HARMONIES.filter((m) => usesSpread(m.key)).map((m) => m.key)).toEqual(["neighbours", "split"]);
  });
  it("a harmony is shown chosen only when the palette is the one it makes", () => {
    const stops = harmonyStops(HARMONY_DEFAULT, false);
    expect(harmonyShown(HARMONY_DEFAULT, false, stops)).toBe(true);
    expect(harmonyShown(HARMONY_DEFAULT, false, RAMPS[0].stops)).toBe(false);
    expect(harmonyShown(HARMONY_DEFAULT, true, stops)).toBe(false);
  });
});

describe("HSV for the colour window", () => {
  it("round-trips a colour", () => {
    for (const hex of ["#ff0000", "#00ff00", "#336699", "#808080", "#000000", "#ffffff"]) expect(hsvToHex(...hexToHsv(hex))).toBe(hex);
  });
  it("reads hue, saturation and value", () => {
    expect(hexToHsv("#ff0000")).toEqual([0, 1, 1]);
    expect(hexToHsv("#0000ff")[0]).toBeCloseTo(240);
    expect(hexToHsv("#808080")[1]).toBe(0);
  });
  it("accepts a typed hex, with or without #, short or long, or nothing", () => {
    expect(parseHex("#ABC")).toBe("#aabbcc");
    expect(parseHex("123456")).toBe("#123456");
    expect(parseHex("12")).toBeNull();
  });
});

describe("a typed hex with an alpha", () => {
  it("keeps the alpha where the control holds one, else takes the first six digits", () => {
    expect(parseHexAlpha("A1B2C380", true)).toBe("#a1b2c380");
    expect(parseHexAlpha(" #a1b2c380 ", false)).toBe("#a1b2c3");
    expect(parseHexAlpha("#1e9", true)).toBe("#11ee99");
    expect(parseHexAlpha("#a1b2c38", true)).toBeNull();
    expect(parseHexAlpha("", true)).toBeNull();
  });
});
