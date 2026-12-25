// A layer's own look: the engine sends a layer's pixels before its effects (colour ones included),
// and the canvas adds them when it puts the layers together. Every small picture of a layer (the
// layer list, the Effects tab, variation and preset tiles, the effect picker) adds them here, in
// the canvas's order, so none shows the layer differently from the canvas, and an edit redraws them
// at once without asking the engine again.
import { runEffects } from "../effects/offscreen";
import { shortSide } from "../effects/space";
import type { Effect, Frame, Layer, Region, Transform } from "../protocol";
import { useApp } from "../state/store";
import { canvasRect } from "./scheduler";

/** A picture as the engine sent it: RGBA8, straight alpha. `region` and `transform` say where on
 *  the canvas it lies and the layer placement it was drawn under (a picture of the whole canvas,
 *  under the layer's own placement, when not given). */
export interface RawPicture {
  pixels: Uint8ClampedArray<ArrayBuffer>;
  width: number;
  height: number;
  region?: Region;
  transform?: Transform;
}

/** What a picture of a layer is drawn with, besides its pixels. */
export type Look = Pick<Layer, "effects" | "effects_on" | "transform" | "effect_scale">;

export function rawPicture(frame: Frame): RawPicture {
  const { width, height, region, transform } = frame.header;
  return { pixels: new Uint8ClampedArray(frame.pixels), width, height, region, transform };
}

/** The effects the canvas shows on a layer, in order; only the first `upTo` of them for a picture of one step. */
export function stackFor(layer: Pick<Layer, "effects" | "effects_on">, upTo = Infinity): Effect[] {
  return layer.effects_on ? layer.effects.filter((e) => e.enabled).slice(0, upTo) : [];
}

/** The canvas's short side, which effect sizes are shares of: the document's, or the picture's own when there is none. */
function short(raw: RawPicture): number {
  const doc = useApp.getState().doc;
  return shortSide(doc ? doc.canvas : { width_px: raw.width, height_px: raw.height });
}

function wholeCanvas(raw: RawPicture): Region {
  const doc = useApp.getState().doc;
  const rect = doc ? canvasRect(doc) : { x0: -raw.width / raw.height, y0: -1, x1: raw.width / raw.height, y1: 1 };
  return { ...rect, width: raw.width, height: raw.height };
}

/** The canvas's part of a picture, in its pixels: all of it, but for one that takes in what was cropped off the canvas. */
export function lookBox(raw: RawPicture): { left: number; top: number; width: number; height: number } {
  const doc = useApp.getState().doc;
  const { region: r } = raw;
  if (!doc?.canvas.reach || !r) return { left: 0, top: 0, width: raw.width, height: raw.height };
  const c = canvasRect(doc);
  const [kx, ky] = [raw.width / (r.x1 - r.x0), raw.height / (r.y1 - r.y0)];
  const at = (v: number, most: number) => Math.min(most, Math.max(0, Math.round(v)));
  const [left, top] = [at((c.x0 - r.x0) * kx, raw.width - 1), at((c.y0 - r.y0) * ky, raw.height - 1)];
  return { left, top, width: Math.max(1, at((c.x1 - r.x0) * kx, raw.width) - left), height: Math.max(1, at((c.y1 - r.y0) * ky, raw.height) - top) };
}

/** The pixels of the canvas (see lookBox) with (the first `upTo` of) the layer's effects, as the canvas shows them. */
export function ownLook(raw: RawPicture, look: Look, upTo?: number): Uint8ClampedArray<ArrayBuffer> {
  const stack = stackFor(look, upTo);
  const canvas = useApp.getState().doc?.canvas;
  const pixels = stack.length ? (runEffects(raw.pixels, raw.width, raw.height, stack, raw.region ?? wholeCanvas(raw), raw.transform ?? look.transform, short(raw) * (look.effect_scale ?? 1), undefined, canvas?.origin ?? undefined) ?? raw.pixels) : raw.pixels;
  const { left, top, width, height } = lookBox(raw);
  if (width === raw.width && height === raw.height) return pixels;
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) out.set(pixels.subarray(((y + top) * raw.width + left) * 4, ((y + top) * raw.width + left + width) * 4), y * width * 4);
  return out;
}

// Pictures waiting for the next animation frame, the latest request for each: a slider drag asks
// many times a frame, and each draw reads the GPU back synchronously.
const queued = new Map<HTMLCanvasElement, () => void>();
let frameAsked = false;

function flush(): void {
  frameAsked = false;
  const jobs = [...queued.values()];
  queued.clear();
  for (const job of jobs) job();
}

function drawNow(canvas: HTMLCanvasElement, raw: RawPicture, look: Look, upTo?: number): void {
  const { width, height } = lookBox(raw);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  canvas.getContext("2d")!.putImageData(new ImageData(ownLook(raw, look, upTo), width, height), 0, 0);
}

/** Draw a layer's picture as the canvas shows it, at the next animation frame: several asks for
 *  one picture within a frame draw it once, with the latest. Nothing happens until both are there. */
export function drawOwnLook(canvas: HTMLCanvasElement | null | undefined, raw: RawPicture | null | undefined, look: Look, upTo?: number): void {
  if (!canvas || !raw) return;
  queued.set(canvas, () => drawNow(canvas, raw, look, upTo));
  if (frameAsked) return;
  frameAsked = true;
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(flush);
  else setTimeout(flush, 0);
}

/**
 * Everything a picture of the layer through its first `upTo` switched-on steps is drawn with:
 * when it changes, the picture is drawn again. Those steps only, so an edit to a later step
 * leaves it alone; the placement only when the picture does not carry its
 * own (`placed`: it has a `transform`), as ownLook then uses that one.
 */
export function lookKey(look: Look, upTo = Infinity, placed = false): string {
  return JSON.stringify([stackFor(look, upTo), placed ? null : look.transform, look.effect_scale]);
}
