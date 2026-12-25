// Evenlab 0.1 by @XorDev (meetevenlab.vercel.app): MIT License, Copyright (c) 2026 The Evenlab authors
// (in full in THIRD_PARTY_LICENSES.txt).
// A colour space like OKLab whose lightness is CIE L* / 100, so one lightness is one contrast in every hue.
// The engine's twin is render/colour_space.py. Also the colour window's lightness / saturation / hue in it.
import { clamp01, fitToRgb, hexToRgb, rgbToHex, toLinear, type RGB } from "./colour";

const TOE = 6 / 29; // below this the curve is a straight line
const curve = (t: number) => (t > TOE ** 3 ? Math.cbrt(t) : t / (3 * TOE ** 2) + 4 / 29);
const uncurve = (u: number) => (u > TOE ? u ** 3 : (u - 4 / 29) * 3 * TOE ** 2);
/** What opens a squeezed chroma again. */
const opening = (C: number) => 1 / Math.max(1.3 - 1.5 * C, 0.1);

export function rgbToEvenlab(rgb: RGB): RGB {
  const [r, g, b] = rgb.map(toLinear);
  const l = curve(0.4250511451 * r + 0.5237604429 * g + 0.051188412 * b);
  const y = curve(0.2126390059 * r + 0.7151686788 * g + 0.0721923154 * b);
  const s = curve(0.0715536254 * r + 0.266547804 * g + 0.6618985705 * b);
  const p = 3.935 * (l - y) - 0.6056 * (y - s);
  const q = 0.2014 * (l - y) + 1.881 * (y - s);
  const k = 1.3 / (1 + 1.5 * Math.hypot(p, q));
  return [1.16 * y - 0.16, p * k, q * k];
}

function evenlabToLinear([L, a, b]: RGB): RGB {
  const k = opening(Math.hypot(a, b));
  const h = (L + 0.16) / 1.16;
  const y = uncurve(h);
  const l = uncurve(h + (0.2500098741 * a + 0.0804922806 * b) * k);
  const s = uncurve(h + (0.026768734 * a - 0.5230137452 * b) * k);
  return [
    3.7132950976 * l - 2.723132836 * y + 0.0098377385 * s,
    -1.1086074284 * l + 2.2705141366 * y - 0.1619067083 * s,
    0.0450176967 * l - 0.6199598375 * y + 1.5749421408 * s,
  ];
}

/** Evenlab to sRGB. A colour outside sRGB loses colourfulness until it fits, keeping its lightness. */
export const evenlabToRgb = (lab: RGB): RGB => fitToRgb(lab, evenlabToLinear);

// The hue people see is not quite the angle in the a-b plane: angle = hue - k0 - k1 cos - k2 sin - k3 exp(-4 - 4 sin).
function hueTerms(L: number, C: number): number[] {
  const c = C * opening(C);
  const q = c / (1 + c);
  const w = L - 0.5;
  return [-0.0292 * q + 0.0557 * w, -0.1398 * q - 0.0988 * w, -0.0754 * q - 0.2376 * w, -0.5594 * q + 0.1603 * w];
}

function lchToEvenlab(L: number, C: number, hue: number): RGB {
  const h = (hue * Math.PI) / 180;
  const k = hueTerms(L, C);
  const angle = h - k[0] - k[1] * Math.cos(h) - k[2] * Math.sin(h) - k[3] * Math.exp(-4 - 4 * Math.sin(h));
  return [L, C * Math.cos(angle), C * Math.sin(angle)];
}

/** Lightness, chroma and hue in degrees. */
export function evenlabToLch([L, a, b]: RGB): RGB {
  const C = Math.hypot(a, b);
  const angle = Math.atan2(b, a);
  const k = hueTerms(L, C);
  let h = angle;
  for (let i = 0; i < 6; i++) {
    // Newton's method
    const cos = Math.cos(h);
    const sin = Math.sin(h);
    const blue = k[3] * Math.exp(-4 - 4 * sin);
    h -= (h - k[0] - k[1] * cos - k[2] * sin - blue - angle) / (1 + k[1] * sin - k[2] * cos + 4 * cos * blue);
  }
  return [L, C, (((h * 180) / Math.PI) % 360 + 360) % 360];
}

/** The most chroma sRGB can show at a lightness and hue. */
function mostChroma(L: number, hue: number): number {
  if (L <= 0 || L >= 1) return 0;
  let lo = 0;
  let hi = 0.6; // sRGB reaches 0.49
  for (let i = 0; i < 16; i++) {
    const mid = (lo + hi) / 2;
    if (evenlabToLinear(lchToEvenlab(L, mid, hue)).every((v) => v >= -1e-5 && v <= 1 + 1e-5)) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** Lightness 0-1, saturation 0-1 (a share of the most sRGB can show there) and hue 0-360: every one is a real colour. */
export type LSH = [number, number, number];

export const lshToHex = ([L, S, h]: LSH): string => rgbToHex(evenlabToRgb(lchToEvenlab(L, S * mostChroma(L, h), h)));

export function hexToLsh(hex: string): LSH {
  const [L, C, h] = evenlabToLch(rgbToEvenlab(hexToRgb(hex)));
  const most = mostChroma(L, h);
  return [clamp01(L), most > 0 ? clamp01(C / most) : 0, h];
}

/** The values to show for a colour: the kept ones while they still make it, else its own, keeping the hue
 * through greys and the hue and saturation through black and white (as picker.ts followHsv). */
export function followLsh(kept: LSH, hex: string): LSH {
  if (lshToHex(kept) === hex.toLowerCase()) return kept;
  const [r, g, b] = hexToRgb(hex);
  const own = hexToLsh(hex);
  if (r !== g || g !== b) return own;
  return [own[0], r === 0 || r === 1 ? kept[1] : 0, kept[2]];
}

/** What each value of one of the three sliders gives, the other two as they are. */
export function lshStrip(at: LSH, which: 0 | 1 | 2): string {
  const n = which === 2 ? 24 : 10;
  const stops = Array.from({ length: n + 1 }, (_, i) => lshToHex(at.map((v, k) => (k === which ? (i / n) * (k === 2 ? 360 : 1) : v)) as LSH));
  return `linear-gradient(to right, ${stops.join(", ")})`;
}
