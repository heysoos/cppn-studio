// The colour window's picker maths: where the pointer sits on the saturation/value square and the
// hue strip, the pictures behind them, and the hue and saturation kept while a colour is grey or black.
import { clamp01, hexToHsv, hsvToHex } from "./colour";

export type HSV = [number, number, number];
type Box = { left: number; top: number; width: number; height: number };

/** [saturation, value] under the pointer: saturation across, value up. */
export function svAt(box: Box, x: number, y: number): [number, number] {
  return [clamp01((x - box.left) / (box.width || 1)), 1 - clamp01((y - box.top) / (box.height || 1))];
}

/** The hue (0-360) under the pointer along the strip. */
export function hueAt(box: Box, x: number): number {
  return clamp01((x - box.left) / (box.width || 1)) * 360;
}

/** The square's picture for a hue: white to the pure hue across, fading to black down. */
export function svSquareCss(hue: number): string {
  const black = hsvToHex(0, 0, 0);
  const white = hsvToHex(0, 0, 1);
  return `linear-gradient(to top, ${black}, transparent), linear-gradient(to right, ${white}, ${hsvToHex(hue, 1, 1)})`;
}

/** Every hue, left to right. */
export function hueStripCss(): string {
  return `linear-gradient(to right, ${[0, 60, 120, 180, 240, 300, 360].map((h) => hsvToHex(h % 360, 1, 1)).join(", ")})`;
}

/** The HSV to show for a colour: the kept one while it still makes that colour, else the colour's
 * own, keeping the hue through greys and the hue and saturation through black. */
export function followHsv(kept: HSV, hex: string): HSV {
  if (hsvToHex(...kept) === hex.toLowerCase()) return kept;
  const [h, s, v] = hexToHsv(hex);
  if (v === 0) return [kept[0], kept[1], 0];
  if (s === 0) return [kept[0], 0, v];
  return [h, s, v];
}
