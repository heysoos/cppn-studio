// The box drawn around a layer in transform mode (Ctrl+T), and what a press on it takes hold of.
// The box frames what the layer shows: the canvas as the layer sees it, or, for an image, its
// pixels that are not transparent.
import { apply, localAffine } from "./gl/affine";
import type { Mask, Transform } from "./protocol";

/** Corners in document coordinates, clockwise from the top left as the layer sees it. */
export type Box = { corners: [number, number][]; centre: [number, number] };
/** Handles 0-3 are the corners, 4-7 the middles of the top, right, bottom and left edges. */
export type Grab = { kind: "move" } | { kind: "rotate" } | { kind: "scale"; handle: number };
/** x0, y0, x1, y1 in the layer's own frame, y down. */
export type Extent = [number, number, number, number];

/** The part of a contain-fitted image that is not transparent, in the layer's frame. `content` is
 * u0, v0, u1, v1 in 0..1 (v down), or null for the whole image. */
export function contentExtent(
  imgW: number,
  imgH: number,
  aspect: number,
  content: [number, number, number, number] | null,
  frame?: number[] | null,
): Extent {
  // the box the raster covers in its layer's units: its frame once it has grown, else fitted to the canvas
  const imgAspect = imgW / imgH;
  const [hx, hy] = imgAspect >= aspect ? [aspect, aspect / imgAspect] : [imgAspect, 1];
  const [fx0, fy0, fx1, fy1] = frame && frame.length === 4 ? frame : [-hx, -hy, hx, hy];
  const [u0, v0, u1, v1] = content ?? [0, 0, 1, 1];
  return [fx0 + u0 * (fx1 - fx0), fy0 + v0 * (fy1 - fy0), fx0 + u1 * (fx1 - fx0), fy0 + v1 * (fy1 - fy0)];
}

export function layerBox(t: Transform, aspect: number, extent?: Extent): Box {
  const [x0, y0, x1, y1] = extent ?? [-aspect, -1, aspect, 1];
  const [c, s] = [Math.cos(t.rotation), Math.sin(t.rotation)];
  const place = (x: number, y: number): [number, number] => [t.tx + c * t.scale_x * x - s * t.scale_y * y, t.ty + s * t.scale_x * x + c * t.scale_y * y];
  return { corners: [place(x0, y0), place(x1, y0), place(x1, y1), place(x0, y1)], centre: place((x0 + x1) / 2, (y0 + y1) / 2) };
}

const ENDLESS = 1e3; // further than any canvas reaches

/** The box, in its layer's frame, around what a linked image mask shows. `frame`: what its image covers in the mask's
 *  space; `content`: the part of that which shows, 0 to 1. Null when it shows without end. The twin of mask_extent in
 *  the engine's document/groups.py. */
export function maskExtent(frame: Extent, content: Extent, mask: Pick<Mask, "transform" | "invert" | "fill">): Extent | null {
  const on = (mask.fill ?? 0) > 0; // what reaches the image's edge goes on past it
  if (!on && mask.invert) return null;
  const [x0, y0, x1, y1] = frame;
  const [u0, v0, u1, v1] = content;
  const [left, right] = [on && u0 <= 0 ? -ENDLESS : x0 + u0 * (x1 - x0), on && u1 >= 1 ? ENDLESS : x0 + u1 * (x1 - x0)];
  const [top, bottom] = [on && v0 <= 0 ? -ENDLESS : y0 + v0 * (y1 - y0), on && v1 >= 1 ? ENDLESS : y0 + v1 * (y1 - y0)];
  const at = layerBox(mask.transform, 1, [left, top, right, bottom]).corners;
  const [xs, ys] = [at.map(([x]) => x), at.map(([, y]) => y)];
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

/** A layer's box cut down to what its mask shows (`on`, in the layer's frame); as it was when they do not meet. */
export function cutBox(t: Transform, box: Box, on: Extent): Box {
  const local = localAffine(t);
  const at = box.corners.map(([x, y]) => apply(local, x, y));
  const [xs, ys] = [at.map(([x]) => x), at.map(([, y]) => y)];
  const cut: Extent = [Math.max(Math.min(...xs), on[0]), Math.max(Math.min(...ys), on[1]), Math.min(Math.max(...xs), on[2]), Math.min(Math.max(...ys), on[3])];
  return cut[2] > cut[0] && cut[3] > cut[1] ? layerBox(t, 1, cut) : box;
}

/** The box around several, square to the placement `t`: a group's, which turns with it. Null around nothing. */
export function boxAround(t: Transform, boxes: Box[]): Box | null {
  if (!boxes.length) return null;
  const local = localAffine(t);
  const at = boxes.flatMap((b) => b.corners.map(([x, y]) => apply(local, x, y)));
  const [xs, ys] = [at.map(([x]) => x), at.map(([, y]) => y)];
  return layerBox(t, 1, [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]);
}

/** What a stroke through `points` (document coordinates) with radius `r` covers of the canvas, in the layer's frame. */
export function strokeExtent(t: Transform, points: [number, number][], r: number, aspect: number): Extent {
  const local = localAffine(t);
  const around = (at: [number, number][], rx: number, ry: number): Extent => {
    const [xs, ys] = [at.map(([x]) => x), at.map(([, y]) => y)];
    return [xs.reduce((a, b) => Math.min(a, b)) - rx, ys.reduce((a, b) => Math.min(a, b)) - ry, xs.reduce((a, b) => Math.max(a, b)) + rx, ys.reduce((a, b) => Math.max(a, b)) + ry];
  };
  const into = (at: [number, number][]) => at.map(([x, y]) => apply(local, x, y));
  const s = around(into(points), r / Math.abs(t.scale_x), r / Math.abs(t.scale_y));
  const c = around(into([[-aspect, -1], [aspect, -1], [aspect, 1], [-aspect, 1]]), 0, 0);
  return [Math.max(s[0], c[0]), Math.max(s[1], c[1]), Math.min(s[2], c[2]), Math.min(s[3], c[3])];
}

/** What each layer of pixels shows, for its box. The engine says it for each image; a stroke gives the
 *  layer a new one, so until that is known the box is what the image painted on shows, and the stroke. */
export class ShownExtents<L extends { id: string; asset: string } = { id: string; asset: string }> {
  /** `over`: the layer with the image the strokes went on; `guess`: what it shows when the engine has not said. */
  private readonly notes = new Map<string, { over: L; guess: Extent | null | undefined; ink?: { seq: number; box: Extent } }>();

  /** `said`: what the engine says a layer's image shows (null: nothing, undefined: not known yet). */
  constructor(private readonly said: (layer: L) => Extent | null | undefined) {}

  /** The command `seq` paints `box` on a layer; `lastAck`: the last command its document holds. */
  grow(layer: L, seq: number, lastAck: number, box: Extent): void {
    if (box[2] <= box[0] || box[3] <= box[1]) return;
    const note = this.notes.get(layer.id);
    if (note?.ink && lastAck < note.ink.seq) this.notes.set(layer.id, { ...note, ink: { seq, box: join(note.ink.box, box) } });
    else this.notes.set(layer.id, { over: layer, guess: this.of(layer, lastAck), ink: { seq, box } });
  }

  copy(from: string, to: string): void {
    const note = this.notes.get(from);
    if (note) this.notes.set(to, note);
  }

  /** What a layer shows: null for nothing, undefined when that is not known. */
  of(layer: L, lastAck: number): Extent | null | undefined {
    const note = this.notes.get(layer.id);
    const said = this.said(layer);
    // answered: the document has the stroke's image, or, undone or refused, the one from before
    const answered = !!note?.ink && lastAck >= note.ink.seq;
    if (!note?.ink || (answered && (said !== undefined || layer.asset === note.over.asset))) {
      if (said !== undefined) this.notes.set(layer.id, { over: layer, guess: said });
      return said !== undefined ? said : note?.guess;
    }
    const before = this.said(note.over);
    const under = before !== undefined ? before : note.guess;
    return under === undefined ? undefined : join(under ?? undefined, note.ink.box);
  }
}

function join(a: Extent | undefined, b: Extent): Extent {
  return a ? [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])] : b;
}

/** Where each handle sits: the four corners, then the middle of each edge. */
export function handles(box: Box): [number, number][] {
  const edges = box.corners.map(([ax, ay], i): [number, number] => {
    const [bx, by] = box.corners[(i + 1) % 4];
    return [(ax + bx) / 2, (ay + by) / 2];
  });
  return [...box.corners, ...edges];
}

/** Whether a document point is inside a box (any turn or flip). */
export function inside(box: Box, x: number, y: number): boolean {
  // the same side of all four edges
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = box.corners[i];
    const [bx, by] = box.corners[(i + 1) % 4];
    const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
    if (cross !== 0) {
      if (sign && Math.sign(cross) !== sign) return false;
      sign = Math.sign(cross);
    }
  }
  return true;
}

/** A handle within `reach` scales, the inside moves, anywhere else turns the layer. */
export function grabAt(box: Box, x: number, y: number, reach: number): Grab {
  let best = -1;
  let nearest = reach;
  handles(box).forEach(([hx, hy], i) => {
    const d = Math.hypot(x - hx, y - hy);
    if (d <= nearest) [best, nearest] = [i, d];
  });
  if (best >= 0) return { kind: "scale", handle: best };
  return inside(box, x, y) ? { kind: "move" } : { kind: "rotate" };
}

/** The point that stays put while a handle is dragged: the opposite handle, or the centre. */
export function scalePivot(box: Box, handle: number, fromCentre: boolean): [number, number] {
  if (fromCentre) return box.centre;
  const opposite = handle < 4 ? (handle + 2) % 4 : 4 + ((handle - 4 + 2) % 4);
  return handles(box)[opposite];
}

/**
 * What dragging a handle to document point (x, y) does, in the frame turned by `rotation` (the
 * layer's): how much to stretch along its x and its y about which point. A side handle stretches
 * its own axis only; a corner stretches both freely, or evenly with `keep` (Shift). The opposite
 * handle stays put, or the centre with `fromCentre` (Alt). Dragging past the pivot flips.
 */
export function stretchAt(box: Box, handle: number, x: number, y: number, rotation: number, keep: boolean, fromCentre: boolean): { pivot: [number, number]; fx: number; fy: number } {
  const pivot = scalePivot(box, handle, fromCentre);
  const [hx, hy] = handles(box)[handle];
  const [c, s] = [Math.cos(rotation), Math.sin(rotation)];
  const frame = (px: number, py: number): [number, number] => [c * (px - pivot[0]) + s * (py - pivot[1]), -s * (px - pivot[0]) + c * (py - pivot[1])];
  const [hu, hv] = frame(hx, hy);
  const [qu, qv] = frame(x, y);
  const safe = (f: number) => (Math.abs(f) < 1e-3 ? (f < 0 ? -1e-3 : 1e-3) : f);
  const side = handle >= 4;
  const alongX = !side || handle === 5 || handle === 7;
  const alongY = !side || handle === 4 || handle === 6;
  if (!side && keep) {
    // how far the pointer has gone along the line from the pivot through the handle
    const f = safe((qu * hu + qv * hv) / (hu * hu + hv * hv || 1e-12));
    return { pivot, fx: f, fy: f };
  }
  const fx = alongX && Math.abs(hu) > 1e-12 ? safe(qu / hu) : 1;
  const fy = alongY && Math.abs(hv) > 1e-12 ? safe(qv / hv) : 1;
  return { pivot, fx, fy };
}

const TURN_STEP = Math.PI / 12;

/** The angle a layer at angle `start` is turned to when the pointer goes round `pivot` from one point
 * to another; `snap` (Shift) puts the angle it ends at on a 15° step. */
export function turnTo(pivot: [number, number], from: [number, number], to: [number, number], start: number, snap: boolean): number {
  const at = ([x, y]: [number, number]) => Math.atan2(y - pivot[1], x - pivot[0]);
  const angle = start + at(to) - at(from);
  return snap ? Math.round(angle / TURN_STEP) * TURN_STEP + 0 : angle; // + 0: never -0
}

const RESIZE = ["ew-resize", "nwse-resize", "ns-resize", "nesw-resize"];

/** The mouse cursor over a grab: resize arrows along the handle's direction, turn, or move. */
export function cursorFor(grab: Grab, box: Box): string {
  if (grab.kind === "move") return "move";
  if (grab.kind === "rotate") return "var(--cursor-rotate)";
  // a side's direction is from the centre to its middle; a corner's halves those of its two sides,
  // so it is diagonal to the layer however wide the box is
  const all = handles(box);
  const unit = ([x, y]: [number, number]): [number, number] => {
    const [dx, dy] = [x - box.centre[0], y - box.centre[1]];
    const n = Math.hypot(dx, dy) || 1;
    return [dx / n, dy / n];
  };
  const h = grab.handle;
  const [a, b] = h >= 4 ? [unit(all[h]), [0, 0]] : [unit(all[4 + h]), unit(all[4 + ((h + 3) % 4)])];
  const angle = Math.atan2(a[1] + b[1], a[0] + b[0]); // y is down, as on screen
  const step = Math.round(angle / (Math.PI / 4));
  return RESIZE[((step % 4) + 4) % 4];
}
