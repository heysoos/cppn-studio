// Palettes for the Gradient output: sampling them as the engine does (render/layer.py
// _gradient_colours), and the ways of making stops: presets, harmonies, cosine waves, picked colours.
import type { GradientStop } from "../protocol";
import { clamp01, hexToRgb, labToRgb, lchToRgb, rgbToHex, rgbToLab, type RGB } from "./colour";
import { evenlabToRgb, rgbToEvenlab } from "./evenlab";

export type Palette = { stops: GradientStop[]; loop: boolean; space: "rgb" | "oklab" | "evenlab" };

/** The stops as the engine lays them out: sorted, and with `loop` squeezed to leave room to blend back. */
export function layout(stops: GradientStop[], loop: boolean): { pos: number[]; cols: string[] } {
  const s = [...stops].sort((a, b) => a[0] - b[0]);
  let pos = s.map((x) => x[0]);
  const cols = s.map((x) => x[1]);
  if (loop) {
    const n = pos.length;
    const span = pos[n - 1] - pos[0];
    const room = 1 - 1 / n;
    if (span > room) pos = pos.map((p) => pos[0] + ((p - pos[0]) * room) / span);
    pos.push(pos[0] + 1);
    cols.push(cols[0]);
  }
  return { pos, cols };
}

/** The colour at t: 0..1 (clamped), or with `loop` any number wrapped into one turn. */
export function sample(p: Palette, t: number): RGB {
  const { pos, cols } = layout(p.stops, p.loop);
  if (p.loop) {
    t = t - Math.floor(t);
    if (t < pos[0]) t += 1;
  }
  let i = pos.findIndex((x) => x > t); // searchsorted(right=True)
  if (i === -1) i = pos.length;
  i = Math.min(Math.max(i, 1), pos.length - 1);
  const w = clamp01((t - pos[i - 1]) / Math.max(1e-12, pos[i] - pos[i - 1]));
  const a = hexToRgb(cols[i - 1]);
  const b = hexToRgb(cols[i]);
  if (p.space !== "rgb") {
    const [into, back] = p.space === "oklab" ? [rgbToLab, labToRgb] : [rgbToEvenlab, evenlabToRgb];
    const la = into(a);
    const lb = into(b);
    return back(la.map((v, k) => v + (lb[k] - v) * w) as RGB);
  }
  return a.map((v, k) => v + (b[k] - v) * w) as RGB;
}

/** A CSS gradient of the palette over one turn (one pass of 0..1). */
export function paletteCss(p: Palette, steps = 32): string {
  const parts: string[] = [];
  for (let i = 0; i <= steps; i++) parts.push(`${rgbToHex(sample(p, i / steps))} ${((i / steps) * 100).toFixed(1)}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}

const even = (hexes: string[]): GradientStop[] => hexes.map((h, i) => [i / (hexes.length - 1), "#" + h]);
const placed = (stops: [number, string][]): GradientStop[] => stops.map(([p, h]) => [p, "#" + h]);

/** Inigo Quilez's cosine palettes (iquilezles.org/articles/palettes): c(t) = a + b·cos(2π(c·t + d)) per
 * channel, sampled to `n` stops. Whole-number c loops. */
export function cosineStops(a: RGB, b: RGB, c: RGB, d: RGB, n = 8): GradientStop[] {
  return Array.from({ length: n }, (_, i) => {
    const t = i / n;
    return [t, rgbToHex([0, 1, 2].map((k) => a[k] + b[k] * Math.cos(2 * Math.PI * (c[k] * t + d[k]))) as RGB)] as GradientStop;
  });
}

export type Preset = { name: string; stops: GradientStop[]; loop: boolean };

// Hex without "#": these are data, not theme colours.
export const RAMPS: Preset[] = [
  { name: "Ink", loop: false, stops: even(["000000", "ffffff"]) },
  { name: "Ember", loop: false, stops: placed([[0, "000000"], [0.3, "5a0a0a"], [0.55, "c2410c"], [0.8, "f6b73c"], [1, "fff6d5"]]) },
  { name: "Deep sea", loop: false, stops: even(["03071e", "023e8a", "0096c7", "90e0ef", "f1faee"]) },
  { name: "Viridis", loop: false, stops: even(["440154", "3b528b", "21918c", "5ec962", "fde725"]) },
  { name: "Magma", loop: false, stops: even(["000004", "51127c", "b73779", "fc8961", "fcfdbf"]) },
  { name: "Sunset", loop: false, stops: even(["2d1b4e", "8b2f6b", "e0605e", "f7a35c", "fde8a6"]) },
  { name: "Mint", loop: false, stops: even(["0b2027", "40798c", "70a9a1", "cfd7c7", "f6f1d1"]) },
  { name: "Duotone", loop: false, stops: even(["1b1f3b", "ff6b6b"]) },
  { name: "Neon", loop: false, stops: even(["0d0221", "ff2a6d", "05d9e8", "d1f7ff"]) },
];

const HALF: RGB = [0.5, 0.5, 0.5];
export const COSINES: Preset[] = [
  // Rainbow to Coral are the values in Quilez's article
  { name: "Rainbow", loop: true, stops: cosineStops(HALF, HALF, [1, 1, 1], [0, 0.33, 0.67]) },
  { name: "Spectral", loop: true, stops: cosineStops(HALF, HALF, [1, 1, 1], [0, 0.1, 0.2]) },
  { name: "Peach", loop: true, stops: cosineStops(HALF, HALF, [1, 1, 1], [0.3, 0.2, 0.2]) },
  { name: "Lime", loop: true, stops: cosineStops(HALF, HALF, [1, 1, 0.5], [0.8, 0.9, 0.3]) },
  { name: "Tropic", loop: true, stops: cosineStops(HALF, HALF, [1, 0.7, 0.4], [0, 0.15, 0.2]) },
  { name: "Acid", loop: true, stops: cosineStops(HALF, HALF, [2, 1, 0], [0.5, 0.2, 0.25], 9) },
  { name: "Coral", loop: true, stops: cosineStops([0.8, 0.5, 0.4], [0.2, 0.4, 0.2], [2, 1, 1], [0, 0.25, 0.25], 9) },
  { name: "Steel", loop: true, stops: cosineStops([0.5, 0.5, 0.55], [0.35, 0.35, 0.4], [1, 1, 1], [0, 0.02, 0.06]) },
  { name: "Candy", loop: true, stops: cosineStops([0.7, 0.55, 0.7], [0.3, 0.35, 0.3], [1, 1, 1], [0, 0.3, 0.6]) },
];

export type Harmony = "opposite" | "neighbours" | "triad" | "split" | "square" | "one";
export const HARMONIES: { key: Harmony; label: string }[] = [
  { key: "opposite", label: "Opposite" },
  { key: "neighbours", label: "Neighbours" },
  { key: "triad", label: "Triad" },
  { key: "split", label: "Split" },
  { key: "square", label: "Square" },
  { key: "one", label: "One hue" },
];

/** The hues (degrees) a harmony picks around a base hue; `spread` opens Neighbours and Split. */
export function harmonyHues(mode: Harmony, base: number, spread: number): number[] {
  const hues = {
    opposite: [base, base + 180],
    neighbours: [base - spread, base, base + spread],
    triad: [base, base + 120, base + 240],
    split: [base, base + 180 - spread, base + 180 + spread],
    square: [base, base + 90, base + 180, base + 270],
    one: [base],
  }[mode];
  return hues.map((h) => ((h % 360) + 360) % 360);
}

/** Neighbours and Split are the harmonies whose colours `spread` moves. */
export const usesSpread = (mode: Harmony) => mode === "neighbours" || mode === "split";

export type HarmonySettings = { mode: Harmony; hue: number; spread: number; chroma: number; ramp: boolean };
export const HARMONY_DEFAULT: HarmonySettings = { mode: "opposite", hue: 30, spread: 30, chroma: 0.14, ramp: true };

/** Stops from a harmony, in OKLCh so every hue is as bright as the others. `ramp` adds a dark start and a
 *  light end (not when the palette loops, where the ends meet). */
export function harmonyStops(h: HarmonySettings, loop: boolean): GradientStop[] {
  let cols: RGB[];
  if (h.mode === "one") cols = [0.32, 0.5, 0.68, 0.84].map((L, i) => lchToRgb(L, h.chroma * (1 - i * 0.12), h.hue + i * 6));
  else {
    const hues = harmonyHues(h.mode, h.hue, h.spread);
    cols = hues.map((hue, i) => lchToRgb(0.55 + (0.2 * i) / Math.max(1, hues.length - 1), h.chroma, hue));
  }
  if (h.ramp && !loop) cols = [lchToRgb(0.16, h.chroma * 0.4, h.hue), ...cols, lchToRgb(0.95, h.chroma * 0.25, h.hue + 20)];
  const n = cols.length;
  return cols.map((c, i) => [loop ? i / n : n > 1 ? i / (n - 1) : 0, rgbToHex(c)] as GradientStop);
}

/** Whether the palette is the one this harmony makes, so its tile shows as chosen. */
export const harmonyShown = (h: HarmonySettings, loop: boolean, stops: GradientStop[]) => samePalette(harmonyStops(h, loop), stops);

export type CosineSettings = { shift: RGB; repeats: number; contrast: number };
export const COSINE_DEFAULT: CosineSettings = { shift: [0.8, 0.9, 0.3], repeats: 1, contrast: 0.5 };

export const cosineFrom = (c: CosineSettings): GradientStop[] =>
  cosineStops(HALF, [c.contrast, c.contrast, c.contrast], [c.repeats, c.repeats, c.repeats], c.shift, Math.max(8, 6 * c.repeats));

/** The palette with picked colours added after its last stop, in the order picked. The stops keep their
 *  proportions and close up to make room: with even stops, the result is even too. */
export function appendStops(stops: GradientStop[], hexes: string[]): GradientStop[] {
  if (!hexes.length) return stops;
  const s = [...stops].sort((a, b) => a[0] - b[0]);
  const n = s.length;
  const total = n + hexes.length - 1;
  const lo = s[0][0];
  const span = s[n - 1][0] - lo || 1;
  const head = s.map(([p, c]) => [(((p - lo) / span) * (n - 1)) / total, c] as GradientStop);
  return [...head, ...hexes.map((c, i) => [(n + i) / total, c] as GradientStop)];
}

export const samePalette = (a: GradientStop[], b: GradientStop[]) => a.length === b.length && a.every((s, i) => s[0] === b[i][0] && s[1].toLowerCase() === b[i][1].toLowerCase());
