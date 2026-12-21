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
  const out: number[] = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (!inside[i]) continue;
      if ((x > 0 && !inside[i - 1]) || (x < width - 1 && !inside[i + 1]) || (y > 0 && !inside[i - width]) || (y < height - 1 && !inside[i + width])) out.push(i);
    }
  }
  return Int32Array.from(out);
}

/** 0 for a dark dash, 1 for a light one: diagonal bands, so the dashes alternate along any line and move with `phase`. */
export function antsShade(x: number, y: number, phase: number): 0 | 1 {
  return Math.floor((((x + y - phase) % (2 * DASH)) + 2 * DASH) % (2 * DASH) / DASH) as 0 | 1;
}

type Outline = { key: Selection; view: string; x0: number; y0: number; width: number; height: number; edges: Int32Array; image: ImageData; canvas: HTMLCanvasElement };

/** The outline worked out once per selection and view, then drawn at any phase. */
export class Ants {
  private outline: Outline | null = null;
  private readonly scratch = document.createElement("canvas");

  /** Draw on `ctx` (CSS pixels, its transform set to the device ratio) the outline of `sel`, clipped to the document's `frame` on screen. */
  draw(ctx: CanvasRenderingContext2D, sel: Selection, view: { width: number; height: number; key: string }, frame: [number, number, number, number], toScreen: (x: number, y: number) => [number, number], phase: number, dark: [number, number, number], light: [number, number, number]): void {
    const o = this.prepare(sel, view, frame, toScreen);
    if (!o) return;
    const data = o.image.data;
    for (const i of o.edges) {
      const x = i % o.width;
      const y = (i - x) / o.width;
      const c = antsShade(x + o.x0, y + o.y0, phase) ? light : dark;
      const k = i * 4;
      data[k] = c[0];
      data[k + 1] = c[1];
      data[k + 2] = c[2];
      data[k + 3] = 255;
    }
    o.canvas.getContext("2d")!.putImageData(o.image, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(o.canvas, o.x0, o.y0);
    ctx.restore();
  }

  private prepare(sel: Selection, view: { width: number; height: number; key: string }, frame: [number, number, number, number], toScreen: (x: number, y: number) => [number, number]): Outline | null {
    if (this.outline && this.outline.key === sel && this.outline.view === view.key) return this.outline;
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
    const canvas = this.outline?.canvas ?? document.createElement("canvas");
    [canvas.width, canvas.height] = [width, height];
    this.outline = { key: sel, view: view.key, x0, y0, width, height, edges: selectionEdges(inside, width, height), image: new ImageData(width, height), canvas };
    return this.outline;
  }
}
