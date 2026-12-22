// The brush and eraser's settings: a tip (render/tips.ts), its size, opacity and flow, and the two
// colours. What keys do to them, and the paint command a stroke sends.
import { TIP_PRESETS, type Tip, type TipName } from "../render/tips";

/**
 * `size` is the diameter in document units (the canvas is 2 high); `on` is what the brush paints;
 * `erase` is Hide (rather than Reveal) on a mask; `tipName` is the preset the tip came from.
 */
export type Brush = Tip & {
  tipName: TipName;
  size: number;
  opacity: number;
  flow: number;
  erase: boolean;
  on: "mask" | "layer";
  colour: string;
  background: string;
};

/** How the D key is described wherever its help shows. */
export const DEFAULT_COLOURS_KEY = "`D`: default colours (white over black)";
export const SWAP_COLOURS_KEY = "`X`: swap colours";

export const SIZE_RANGE = [0.005, 2] as const;
export const DEFAULT_BRUSH: Brush = {
  ...TIP_PRESETS.hard.tip,
  tipName: "hard",
  flow: TIP_PRESETS.hard.flow,
  size: 0.3,
  opacity: 1,
  erase: false,
  on: "layer",
  colour: "#ffffff", // theme-ok: paint, not a UI colour
  background: "#000000", // theme-ok: paint, not a UI colour
};

export function tipOf(brush: Brush): Tip {
  const { shape, hardness, angle, roundness, spacing, scatter } = brush;
  return { shape, hardness, angle, roundness, spacing, scatter };
}

/** A preset tip and its flow; size, opacity and colours stay. */
export function pickTip(name: TipName): Partial<Brush> {
  return { ...TIP_PRESETS[name].tip, flow: TIP_PRESETS[name].flow, tipName: name };
}

/** The tips a mask offers: a mask is soft-edged coverage, not texture. */
export const MASK_TIPS: TipName[] = ["hard", "soft", "airbrush", "chalk"];

/** What a brush needs to paint a mask: a mask tip in place of a pixel-only one, or null if it has one. */
export function forMask(brush: Brush): Partial<Brush> | null {
  return MASK_TIPS.includes(brush.tipName) ? null : pickTip("hard");
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/**
 * What a key does to the brush while the brush or eraser is the tool, or null if nothing:
 * `[` `]` size, Shift with them hardness, 0-9 opacity, X swaps the colours (on a mask, hide and reveal), D gives the default colours (white over black).
 */
export function brushKey(brush: Brush, key: string, shift: boolean, onMask: boolean, _tool: "brush" | "eraser"): Partial<Brush> | null {
  const down = key === "{" || (shift && key === "[");
  const up = key === "}" || (shift && key === "]");
  if (down || up) return { hardness: clamp(Math.round((brush.hardness + (up ? 0.25 : -0.25)) * 100) / 100, 0, 1) };
  if (key === "[" || key === "]") return { size: clamp(brush.size * (key === "]" ? 1.2 : 1 / 1.2), SIZE_RANGE[0], SIZE_RANGE[1]) };
  if (/^[0-9]$/.test(key)) return { opacity: key === "0" ? 1 : Number(key) / 10 };
  return colourKey(brush, key, onMask);
}

/**
 * The two colours' keys, whichever tool is chosen: X swaps them, D sets the default colours
 * (white over black). On a mask the pair is Reveal (white) and Hide (black): X flips them, D reveals.
 */
export function colourKey(brush: Brush, key: string, onMask: boolean): Partial<Brush> | null {
  if (key === "x") return onMask ? { erase: !brush.erase } : { colour: brush.background, background: brush.colour };
  if (key === "d") return onMask ? { erase: false } : { colour: DEFAULT_BRUSH.colour, background: DEFAULT_BRUSH.background };
  return null;
}

/** Whether a key press would change the paint colours. */
export function changesColours({ key, ctrlKey, metaKey }: { key: string; ctrlKey: boolean; metaKey: boolean }): boolean {
  return !ctrlKey && !metaKey && colourKey(DEFAULT_BRUSH, key.toLowerCase(), false) !== null;
}

/** The colours the swatches show, front first: the pair on pixels, greys on a mask (a stroke's effect). */
export function swatchColours(brush: Brush, onMask: boolean): [string, string] {
  const reveal = "#ffffff"; // theme-ok: a mask's white
  const hide = "#000000"; // theme-ok: a mask's black
  if (onMask) return brush.erase ? [hide, reveal] : [reveal, hide];
  return [brush.colour, brush.background];
}

/** The paint command for a finished stroke. The eraser removes pixels, and on a mask hides. */
export function strokeCommand(brush: Brush, tool: "brush" | "eraser", on: "mask" | "layer", id: string, points: [number, number][], seed: number) {
  const erase = tool === "eraser" || (on === "mask" && brush.erase);
  return { op: "paint", id, on, points, size: brush.size, opacity: brush.opacity, flow: brush.flow, tip: tipOf(brush), seed, erase, colour: brush.colour };
}
