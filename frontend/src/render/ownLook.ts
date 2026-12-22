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
export type Look = Pick<Layer, "effects" | "effects_on" | "transform">;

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

/** The pixels with (the first `upTo` of) the layer's effects, as the canvas shows them. */
export function ownLook(raw: RawPicture, look: Look, upTo?: number): Uint8ClampedArray<ArrayBuffer> {
  const stack = stackFor(look, upTo);
  if (!stack.length) return raw.pixels;
  return runEffects(raw.pixels, raw.width, raw.height, stack, raw.region ?? wholeCanvas(raw), raw.transform ?? look.transform, short(raw)) ?? raw.pixels;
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
  if (canvas.width !== raw.width) canvas.width = raw.width;
  if (canvas.height !== raw.height) canvas.height = raw.height;
  canvas.getContext("2d")!.putImageData(new ImageData(ownLook(raw, look, upTo), raw.width, raw.height), 0, 0);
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
  return JSON.stringify([stackFor(look, upTo), placed ? null : look.transform]);
}
