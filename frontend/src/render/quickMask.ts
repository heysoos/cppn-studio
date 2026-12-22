// Quick mask on the canvas: the selection as a red wash over what is not selected, or as the mask alone,
// at the screen's resolution. A stroke is stamped into it as it is drawn, dab for dab as the engine will,
// and stays until the selection with it comes back.
import type { Brush } from "../state/brush";
import { paintSelection, type Selection } from "../state/selection";
import type { QuickView } from "../state/quickMode";
import { Stamper, type Box } from "./tips";

const WASH = "rgb(255 26 20 / 0.62)"; // theme-ok: the wash a layer's mask has (gl/shaders.ts), not a UI colour
type Point = [number, number];
export type QuickStroke = { brush: Brush; erase: boolean; seed: number; points: Point[] };
type ToDevice = (x: number, y: number) => Point;

const all = (canvas: HTMLCanvasElement): Box => ({ x0: 0, y0: 0, x1: canvas.width, y1: canvas.height });
const join = (a: Box | null, b: Box): Box => (a ? { x0: Math.min(a.x0, b.x0), y0: Math.min(a.y0, b.y0), x1: Math.max(a.x1, b.x1), y1: Math.max(a.y1, b.y1) } : b);

/** The strokes the engine's selection does not have yet, given what has changed since the last look. An
 * edit made here (the selection changed, and no answer came) replaced the selection with all of them. */
export function stillWaiting<T extends { seq: number }>(waiting: T[], selectionChanged: boolean, ack: number, lastAck: number): T[] {
  if (selectionChanged && ack === lastAck) return [];
  return waiting.filter((s) => s.seq > ack);
}

export class QuickMask {
  /** The selection with the finished strokes; that with the stroke being drawn; that stroke. White, as opaque as selected. */
  private base = document.createElement("canvas");
  private readonly shown = document.createElement("canvas");
  private readonly fresh = document.createElement("canvas");
  private waiting: (QuickStroke & { seq: number })[] = [];
  private settled: { selection: Selection | null; ack: number } | null = null;
  private view = "";
  private look = "";
  private live: { stamper: Stamper; stroke: QuickStroke } | null = null;
  private dirty: Box | null = null; // what to put together again before it is next shown

  constructor(private readonly canvas: HTMLCanvasElement) {}

  /** Turned off: nothing is shown, and nothing remembered. */
  clear(): void {
    if (!this.settled) return;
    this.canvas.getContext("2d")!.clearRect(0, 0, this.canvas.width, this.canvas.height);
    [this.settled, this.live, this.waiting, this.view, this.look, this.dirty] = [null, null, [], "", "", null];
  }

  begin(stroke: QuickStroke, stamper: Stamper): void {
    this.live = { stamper, stroke };
    this.stamped();
  }

  /** Take in the dabs stamped since last time. */
  stamped(): void {
    const box = this.live?.stamper.takeFresh();
    if (!this.live || !box) return;
    lay(this.fresh, this.live.stamper, box, this.live.stroke.brush.opacity);
    this.dirty = join(this.dirty, box);
  }

  /** The stroke is over and was sent as command `seq`. */
  finish(seq: number): void {
    if (!this.live) return;
    this.stamped();
    this.compose();
    this.waiting.push({ ...this.live.stroke, seq });
    const { box } = this.live.stamper;
    this.live = null;
    const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
    if (!(w > 0 && h > 0)) return;
    const ctx = this.base.getContext("2d")!;
    ctx.clearRect(box.x0, box.y0, w, h);
    ctx.drawImage(this.shown, box.x0, box.y0, w, h, box.x0, box.y0, w, h);
    this.fresh.getContext("2d")!.clearRect(box.x0, box.y0, w, h);
  }

  /** The stroke being drawn is dropped. */
  cancel(): void {
    if (!this.live) return;
    this.live = null;
    this.fresh.getContext("2d")!.clearRect(0, 0, this.fresh.width, this.fresh.height);
    this.dirty = all(this.canvas);
  }

  /** Draw it as it now is. `ready`: the selection's picture is here. `scale`: device pixels per document unit.
   *  `frame`: the document's box on screen, in device pixels. */
  show(now: { selection: Selection | null; ready: boolean; ack: number; view: string; look: QuickView; toDevice: ToDevice; scale: number; frame: [number, number, number, number] }): void {
    const { canvas } = this;
    const first = !this.settled;
    let again = first || this.view !== now.view;
    if (now.ready && (first || this.settled!.selection !== now.selection || this.waiting.some((s) => s.seq <= now.ack))) {
      this.waiting = first ? [] : stillWaiting(this.waiting, this.settled!.selection !== now.selection, now.ack, this.settled!.ack);
      this.settled = { selection: now.selection, ack: now.ack };
      again = true;
    } else if (first) this.settled = { selection: null, ack: now.ack };
    if (again) {
      this.view = now.view;
      for (const c of [this.base, this.shown, this.fresh]) if (c.width !== canvas.width || c.height !== canvas.height) [c.width, c.height] = [canvas.width, canvas.height];
      const ctx = this.base.getContext("2d")!;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (this.settled!.selection) paintSelection(ctx, this.settled!.selection, now.toDevice);
      for (const stroke of this.waiting) this.redraw(ctx, stroke, now.toDevice, now.scale);
    }
    if (again || this.look !== now.look) this.dirty = all(canvas);
    this.look = now.look;
    const box = this.compose();
    if (!box) return;
    const ctx = canvas.getContext("2d")!;
    const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
    const [left, top, right, bottom] = now.frame;
    ctx.save();
    ctx.clearRect(box.x0, box.y0, w, h);
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    ctx.fillStyle = now.look === "mask" ? "black" : WASH; // theme-ok: a mask's black
    ctx.fillRect(box.x0, box.y0, w, h);
    if (now.look === "overlay") ctx.globalCompositeOperation = "destination-out";
    ctx.drawImage(this.shown, box.x0, box.y0, w, h, box.x0, box.y0, w, h);
    ctx.restore();
  }

  /** The mask as it is shown, as a picture as opaque as each pixel is selected (for tests in the page). */
  get strength(): HTMLCanvasElement {
    return this.shown;
  }

  /** Put the stroke being drawn on the finished ones, where something changed. Returns where. */
  private compose(): Box | null {
    const box = this.dirty;
    this.dirty = null;
    if (!box) return null;
    const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
    if (w <= 0 || h <= 0) return null;
    const ctx = this.shown.getContext("2d")!;
    ctx.clearRect(box.x0, box.y0, w, h);
    ctx.drawImage(this.base, box.x0, box.y0, w, h, box.x0, box.y0, w, h);
    if (this.live) {
      ctx.globalCompositeOperation = this.live.stroke.erase ? "destination-out" : "source-over";
      ctx.drawImage(this.fresh, box.x0, box.y0, w, h, box.x0, box.y0, w, h);
      ctx.globalCompositeOperation = "source-over";
    }
    return box;
  }

  /** A finished stroke drawn again, for another view or on another selection. */
  private redraw(ctx: CanvasRenderingContext2D, { brush, erase, seed, points }: QuickStroke, toDevice: ToDevice, scale: number): void {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [ctx.canvas.width, ctx.canvas.height];
    const stamper = new Stamper(canvas.width, canvas.height, Math.max(0.5, (brush.size / 2) * scale), brush, brush.flow, seed, toDevice(...points[0]));
    for (const p of points.slice(1)) stamper.lineTo(...toDevice(...p));
    stamper.finish();
    const box = stamper.takeFresh();
    if (!box) return;
    lay(canvas, stamper, box, brush.opacity);
    ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
    ctx.drawImage(canvas, 0, 0);
    ctx.globalCompositeOperation = "source-over";
  }
}

/** A box of a stroke's coverage, times its opacity, as white of that opacity. */
function lay(canvas: HTMLCanvasElement, stamper: Stamper, box: Box, opacity: number): void {
  const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
  if (w <= 0 || h <= 0) return;
  const image = new ImageData(w, h);
  const px = new Uint32Array(image.data.buffer);
  for (let y = 0; y < h; y++) for (let x = 0, i = (box.y0 + y) * stamper.width + box.x0, k = y * w; x < w; x++, i++, k++) px[k] = (Math.round(stamper.at(i) * opacity * 255) << 24) | 0xffffff;
  canvas.getContext("2d")!.putImageData(image, box.x0, box.y0);
}
