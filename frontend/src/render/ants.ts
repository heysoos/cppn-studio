// The selection's outline as marching ants: the edge of what is selected (however its shapes were
// added and taken away), in screen pixels, dashed dark and light. The dashes stand still while a
// marquee is dragged and march once the selection is made.
import { paintSelection, selectionHas, type Selection } from "../state/selection";

const DASH = 4; // screen pixels per dash
export const MARCH_MS = 90; // how often the dashes take a step

/** 1 where the pixel (centre) is selected: for tests and as the rule the canvas version follows. */
export function insideGrid(sel: Selection, width: number, height: number, toDoc: (x: number, y: number) => [number, number]): Uint8Array {
  const out = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) out[y * width + x] = selectionHas(sel, toDoc(x + 0.5, y + 0.5)) ? 1 : 0;
  return out;
}

/** The selected pixels next to one that is not (along a side): the outline, as indices y * width + x.
 * Past the grid's border counts as more of the same, so a selection running off screen has no line there. */
export function selectionEdges(inside: Uint8Array, width: number, height: number): Int32Array {
  const out = new Int32Array(width * height); // (text or noise has a great many: an array that grows is slow)
  let n = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!inside[i]) continue;
      if ((x > 0 && !inside[i - 1]) || (x < width - 1 && !inside[i + 1]) || (y > 0 && !inside[i - width]) || (y < height - 1 && !inside[i + width])) out[n++] = i;
    }
  }
  return out.slice(0, n);
}

/** 0 for a dark dash, 1 for a light one: diagonal bands, so the dashes alternate along any line and move with `phase`. */
export function antsShade(x: number, y: number, phase: number): 0 | 1 {
  return Math.floor((((x + y - phase) % (2 * DASH)) + 2 * DASH) % (2 * DASH) / DASH) as 0 | 1;
}

/** The screen (CSS pixels) and the view on it; `key` changes with either. */
export type AntsView = { width: number; height: number; key: string; cx: number; cy: number; zoom: number };

/** `edges` is the outline, opaque; `canvas` that in the dashes' two colours; `ms` what it took to find. */
type Outline = { key: Selection; view: AntsView; ms: number; x0: number; y0: number; width: number; height: number; edges: HTMLCanvasElement; canvas: HTMLCanvasElement };

const SLOW_MS = 4; // an outline that takes longer to find is not found again for every frame of a pan or a zoom
const STILL_MS = 150; // it is once the view has been still for so long

/** Where a picture made for view `from` goes on the screen of view `to`: scaled by `k`, then moved. */
export function carried(from: AntsView, to: AntsView): { k: number; x: number; y: number } {
  const k = to.zoom / from.zoom;
  return { k, x: to.width / 2 + (from.cx - to.cx) * to.zoom - (from.width / 2) * k, y: to.height / 2 + (from.cy - to.cy) * to.zoom - (from.height / 2) * k };
}

/** The dashes at phase 0 as a tile that repeats. */
function dashes(dark: [number, number, number], light: [number, number, number]): HTMLCanvasElement {
  const tile = document.createElement("canvas");
  [tile.width, tile.height] = [2 * DASH, 2 * DASH];
  const image = new ImageData(tile.width, tile.height);
  for (let y = 0; y < tile.height; y++) for (let x = 0; x < tile.width; x++) image.data.set([...(antsShade(x, y, 0) ? light : dark), 255], (y * tile.width + x) * 4);
  tile.getContext("2d")!.putImageData(image, 0, 0);
  return tile;
}

/** The outline worked out once per selection and view, then drawn at any phase. */
export class Ants {
  private outline: Outline | null = null;
  private readonly scratch = document.createElement("canvas");
  private moved = { key: "", at: -Infinity }; // when the view last changed
  private tile: { ink: string; canvas: HTMLCanvasElement } | null = null;

  /** Draw on `ctx` (CSS pixels, its transform set to the device ratio) the outline of `sel`, clipped to the document's `frame` on screen. */
  draw(ctx: CanvasRenderingContext2D, sel: Selection, view: AntsView, frame: [number, number, number, number], toScreen: (x: number, y: number) => [number, number], phase: number, dark: [number, number, number], light: [number, number, number]): void {
    const o = this.prepare(sel, view, frame, toScreen);
    if (!o) return;
    // the dashes laid over all of it and cut to the outline: a step costs the same however long the outline is
    const ink = `${dark} ${light}`;
    if (this.tile?.ink !== ink) this.tile = { ink, canvas: dashes(dark, light) };
    const octx = o.canvas.getContext("2d")!;
    const paint = octx.createPattern(this.tile.canvas, "repeat")!;
    const period = 2 * DASH;
    const shift = (((phase - o.x0 - o.y0) % period) + period) % period;
    octx.globalCompositeOperation = "copy";
    octx.setTransform(1, 0, 0, 1, shift, 0);
    octx.fillStyle = paint;
    octx.fillRect(-shift, 0, o.width, o.height);
    octx.setTransform(1, 0, 0, 1, 0, 0);
    octx.globalCompositeOperation = "destination-in";
    octx.drawImage(o.edges, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    if (o.view.key !== view.key) {
      const { k, x, y } = carried(o.view, view);
      ctx.translate(x, y);
      ctx.scale(k, k);
    }
    ctx.drawImage(o.canvas, o.x0, o.y0);
    ctx.restore();
  }

  private prepare(sel: Selection, view: AntsView, frame: [number, number, number, number], toScreen: (x: number, y: number) => [number, number]): Outline | null {
    const now = performance.now();
    if (this.moved.key !== view.key) this.moved = { key: view.key, at: now };
    if (this.outline && this.outline.key === sel) {
      if (this.outline.view.key === view.key) return this.outline;
      // while the view moves the outline goes along as it is; the next step of the march finds it anew
      if (this.outline.ms > SLOW_MS && now - this.moved.at < STILL_MS) return this.outline;
    }
    // the part of the screen the selection can reach: the document there, one pixel wider so its border shows
    const x0 = Math.max(0, Math.floor(frame[0]) - 1);
    const y0 = Math.max(0, Math.floor(frame[1]) - 1);
    const x1 = Math.min(Math.ceil(view.width), Math.ceil(frame[2]) + 1);
    const y1 = Math.min(Math.ceil(view.height), Math.ceil(frame[3]) + 1);
    const [width, height] = [x1 - x0, y1 - y0];
    if (width <= 0 || height <= 0) return (this.outline = null);
    const s = this.scratch;
    [s.width, s.height] = [width, height];
    const sctx = s.getContext("2d", { willReadFrequently: true })!;
    sctx.clearRect(0, 0, width, height);
    sctx.save();
    sctx.beginPath();
    sctx.rect(frame[0] - x0, frame[1] - y0, frame[2] - frame[0], frame[3] - frame[1]);
    sctx.clip(); // a selection never reaches past the document
    paintSelection(sctx, sel, (x, y) => {
      const [sx, sy] = toScreen(x, y);
      return [sx - x0, sy - y0];
    });
    sctx.restore();
    const alpha = sctx.getImageData(0, 0, width, height).data;
    const inside = new Uint8Array(width * height);
    for (let i = 0; i < inside.length; i++) inside[i] = alpha[i * 4 + 3] >= 128 ? 1 : 0;
    const [edges, canvas] = this.outline ? [this.outline.edges, this.outline.canvas] : [document.createElement("canvas"), document.createElement("canvas")];
    for (const c of [edges, canvas]) [c.width, c.height] = [width, height];
    const image = new ImageData(width, height);
    const px = new Uint32Array(image.data.buffer);
    for (const i of selectionEdges(inside, width, height)) px[i] = 0xffffffff;
    edges.getContext("2d")!.putImageData(image, 0, 0);
    this.outline = { key: sel, view, ms: performance.now() - now, x0, y0, width, height, edges, canvas };
    return this.outline;
  }
}
