// Brush strokes that were sent to the engine and are not in its pictures yet. They stay on screen,
// merged in the order they were drawn, until the engine's picture holding all of them arrives:
// a stroke is never taken off the screen to make room for the next one.

export type StrokePaint = {
  /** 1 paints the mask toward `value`, 2 paints `colour` on the pixels, 3 erases pixels. */
  mode: 1 | 2 | 3;
  opacity: number;
  value: number;
  colour: [number, number, number];
};

export type Rect = { x: number; y: number; width: number; height: number };

export class PendingStrokes {
  /** What the strokes add up to, straight alpha, rows from the top: grey mask values, or paint. */
  readonly over: Uint8Array;
  /** How much of the layer's own pixels the erasing strokes took away. */
  readonly cut: Uint8Array;
  /** The sequence number of the last stroke's command. */
  seq = 0;
  dirty = true;
  /** The part of the document that was on screen when the strokes were drawn: the buffer covers exactly it. */
  window = { cx: 0, cy: 0, halfX: 1, halfY: 1 };

  constructor(
    readonly layer: string,
    readonly kind: "mask" | "layer",
    readonly width: number,
    readonly height: number,
  ) {
    this.over = new Uint8Array(width * height * 4);
    this.cut = new Uint8Array(width * height);
  }

  /**
   * Add a finished stroke. `coverage` is RGBA rows of `rect` with the brush coverage in the red
   * channel. The stroke goes over the earlier ones exactly as the engine applies them in turn.
   */
  bake(coverage: Uint8ClampedArray | Uint8Array, rect: Rect, paint: StrokePaint, seq: number): void {
    const { over, cut } = this;
    const colour = paint.mode === 1 ? [paint.value, paint.value, paint.value] : paint.colour;
    for (let row = 0; row < rect.height; row++) {
      const y = rect.y + row;
      if (y < 0 || y >= this.height) continue;
      for (let col = 0; col < rect.width; col++) {
        const x = rect.x + col;
        if (x < 0 || x >= this.width) continue;
        const s = (coverage[(row * rect.width + col) * 4] / 255) * paint.opacity;
        if (s <= 0) continue;
        const i = (y * this.width + x) * 4;
        const a = over[i + 3] / 255;
        if (paint.mode === 3) {
          over[i + 3] = Math.round(a * (1 - s) * 255);
          const c = y * this.width + x;
          cut[c] = Math.round((1 - (1 - cut[c] / 255) * (1 - s)) * 255);
          continue;
        }
        const na = s + a * (1 - s);
        for (let k = 0; k < 3; k++) over[i + k] = Math.round((colour[k] * 255 * s + over[i + k] * a * (1 - s)) / na);
        over[i + 3] = Math.round(na * 255);
      }
    }
    this.seq = seq;
    this.dirty = true;
  }

  /**
   * Whether there is nothing to wait for: the engine has answered the last stroke, and the picture
   * on screen (`cachedKey`) is already the one the document calls for. That is a stroke that was
   * undone or refused, and no picture will arrive to take its place.
   */
  nothingComing(lastAck: number, currentKey: string | null | undefined, cachedKey: string | undefined): boolean {
    return lastAck >= this.seq && (currentKey == null || currentKey === cachedKey);
  }

  /**
   * Whether an engine picture with this key holds every stroke: the engine has answered the last
   * stroke (`lastAck`), and the picture is the one the document now calls for (`currentKey`).
   */
  confirmedBy(key: string | undefined, lastAck: number, currentKey: string | null | undefined): boolean {
    return lastAck >= this.seq && key !== undefined && key === currentKey;
  }
}

/**
 * Whether a layer that has no picture from the engine yet is drawn as clear pixels anyway: a stroke
 * on its pixels, being drawn or waiting, has to show from its first dab (a new paint layer has no
 * picture until the engine has made the layer and drawn it). Mask strokes need the layer's own picture.
 */
export function drawsBlank(layer: string, live: { layer: string; mode: number } | null, pending: { layer: string; kind: "mask" | "layer" } | null): boolean {
  return (live?.layer === layer && live.mode !== 1) || (pending?.layer === layer && pending.kind === "layer");
}
