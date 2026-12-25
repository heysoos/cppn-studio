// Colour maths for palettes: sRGB <-> OKLab, and OKLCh with a clip that keeps the hue.
// Colours are [r, g, b] in 0..1 (sRGB, gamma encoded) unless named linear.

export type RGB = [number, number, number];

export const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
export const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const toGamma = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);

export function rgbToLab(rgb: RGB): RGB {
  const [r, g, b] = rgb.map(toLinear);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function labToLinear([L, a, b]: RGB): RGB {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
}

/** OKLab to sRGB. A colour outside sRGB loses colourfulness until it fits, keeping its hue and lightness. */
export const labToRgb = (lab: RGB): RGB => fitToRgb(lab, labToLinear);

/** The same for any space of lightness and two colour axes that `toLin` turns into linear sRGB. */
export function fitToRgb(lab: RGB, toLin: (lab: RGB) => RGB): RGB {
  const L = clamp01(lab[0]);
  const fits = (k: number) => toLin([L, lab[1] * k, lab[2] * k]).every((v) => v >= -1e-4 && v <= 1 + 1e-4);
  let k = 1;
  if (!fits(1)) {
    let lo = 0;
    let hi = 1;
    for (let i = 0; i < 12; i++) {
      const mid = (lo + hi) / 2;
      if (fits(mid)) lo = mid;
      else hi = mid;
    }
    k = lo;
  }
  return toLin([L, lab[1] * k, lab[2] * k]).map((v) => clamp01(toGamma(clamp01(v)))) as RGB;
}

/** Lightness 0..1, chroma (about 0..0.35) and hue in degrees. */
export function lchToRgb(L: number, C: number, hue: number): RGB {
  const h = (hue * Math.PI) / 180;
  return labToRgb([L, C * Math.cos(h), C * Math.sin(h)]);
}

export function rgbToLch(rgb: RGB): RGB {
  const [L, a, b] = rgbToLab(rgb);
  return [L, Math.hypot(a, b), ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360];
}

/** "#rrggbb" (or "rrggbb") to [r, g, b]. */
export function hexToRgb(hex: string): RGB {
  const h = hex.replace(/^#/, "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) as RGB;
}

export function rgbToHex(rgb: RGB): string {
  return "#" + rgb.map((v) => Math.round(clamp01(v) * 255).toString(16).padStart(2, "0")).join("");
}

/** [hue 0-360, saturation 0-1, value 0-1] of "#rrggbb". */
export function hexToHsv(hex: string): [number, number, number] {
  const [r, g, b] = hexToRgb(hex);
  const max = Math.max(r, g, b);
  const d = max - Math.min(r, g, b);
  let h = 0;
  if (d > 0) {
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h = (h * 60 + 360) % 360;
  }
  return [h, max === 0 ? 0 : d / max, max];
}

export function hsvToHex(h: number, s: number, v: number): string {
  const f = (n: number) => {
    const k = (n + h / 60) % 6;
    return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
  };
  return rgbToHex([f(5), f(3), f(1)]);
}

/** A typed colour, short or long, with or without the hash, as seven characters; null if it is not one. */
export function parseHex(text: string): string | null {
  const t = text.trim().replace(/^#/, "").toLowerCase();
  if (/^[0-9a-f]{3}$/.test(t)) return "#" + [...t].map((c) => c + c).join("");
  return /^[0-9a-f]{6}$/.test(t) ? "#" + t : null;
}

/** A typed colour that may end in an alpha. Where the control holds none (`alpha` false) the first six digits count. */
export function parseHexAlpha(text: string, alpha: boolean): string | null {
  const t = text.trim().replace(/^#/, "").toLowerCase();
  if (!/^[0-9a-f]{8}$/.test(t)) return parseHex(text);
  return "#" + (alpha ? t : t.slice(0, 6));
}
