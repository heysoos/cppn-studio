// The marquee's selection and the Fill tool's command. A selection is a rectangle or an ellipse in
// document coordinates; the engine reads the same shape (paint/selection.py).
import type { Affine, Doc, Layer, Transform } from "../protocol";
import { apply, compose, invert, placeAffine } from "../gl/affine";
import { coverAt, coverOf, coverSettled } from "../render/covers";

export type SelectionShape = "rect" | "ellipse";
/** `pixels`: a grey picture of how much each pixel is selected (`asset`), filling its box. `matrix`, when there is one, places the shape (its box is then in its own space) in the document:
 * a shape that turned or stretched with the layer it was drawn on. */
type Part = { shape: SelectionShape | "pixels"; box: [number, number, number, number]; asset?: string; matrix?: Affine };
export type SelectionOp = "new" | "add" | "subtract";
/** One shape, then more added or taken away in order; `invert` selects everything else. */
export type Selection = Part & { more?: (Part & { op: "add" | "subtract" })[]; invert?: boolean };
export type FillMode = "colour" | "linear" | "radial";
/** A gradient from `from` to `to` in document coordinates, through colour stops at 0..1. */
export type Gradient = { kind: "linear" | "radial"; from: [number, number]; to: [number, number]; stops: [number, string][] };
/** `stops` is the gradient's own colours; null means foreground to background, which follow X and D. */
export type FillSettings = { mode: FillMode; opacity: number; stops: [number, string][] | null };
export const DEFAULT_FILL: FillSettings = { mode: "colour", opacity: 1, stops: null };

/** The stops a gradient on pixels lays down; on a mask it is always `colour` to `second` (Reveal and Hide). */
export function fillStops(fill: FillSettings, on: "layer" | "mask", colour: string, second: string): [number, string][] {
  return on === "layer" && fill.stops ? fill.stops : [[0, colour], [1, second]];
}

const TINY = 0.004; // a drag shorter than this, in document units, is a click

/** The selection a marquee drag from `a` to `b` makes; Shift makes it square, Alt grows it from `a` as the centre. */
export function selectionFromDrag(a: [number, number], b: [number, number], shape: SelectionShape, square: boolean, fromCentre: boolean): Selection | null {
  let dx = b[0] - a[0];
  let dy = b[1] - a[1];
  if (Math.hypot(dx, dy) < TINY) return null;
  if (square) {
    const side = Math.max(Math.abs(dx), Math.abs(dy));
    dx = Math.sign(dx || 1) * side;
    dy = Math.sign(dy || 1) * side;
  }
  const [x0, y0] = fromCentre ? [a[0] - dx, a[1] - dy] : a;
  const [x1, y1] = square ? [a[0] + dx, a[1] + dy] : b;
  return { shape, box: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)] };
}

/** As many added or taken-away shapes as the engine takes (paint/selection.py). */
export const MAX_PARTS = 64;

/** `prev` with `next` put in its place, added to it, or taken out of it. */
export function combineSelection(prev: Selection | null, next: Selection, op: SelectionOp): Selection | null {
  if (op === "new" || !prev) return op === "subtract" ? null : next;
  if ((prev.more?.length ?? 0) >= MAX_PARTS) return prev;
  // an inverted selection inverts after its parts, so adding to it takes the part out first
  const part = { shape: next.shape, box: next.box, ...(next.asset && { asset: next.asset }), op: prev.invert ? (op === "add" ? "subtract" : "add") : op } as const;
  return { ...prev, more: [...(prev.more ?? []), part] };
}

export function invertSelection(sel: Selection): Selection {
  const { invert, ...rest } = sel;
  return invert ? rest : { ...rest, invert: true };
}

export function moveSelection(sel: Selection, dx: number, dy: number): Selection {
  return transformSelection(sel, [1, 0, 0, 1, dx, dy]);
}

/** Every shape of the selection carried by `m` (document -> document). A move or a scale along the
 * axes keeps a plain box; a turn or a slant gives the shape a matrix. */
export function transformSelection(sel: Selection, m: Affine): Selection {
  const axial = Math.abs(m[1]) < 1e-12 && Math.abs(m[2]) < 1e-12;
  const carry = <P extends Part>(p: P): P => {
    if (!p.matrix && axial) {
      const [ax, ay] = apply(m, p.box[0], p.box[1]);
      const [bx, by] = apply(m, p.box[2], p.box[3]);
      return { ...p, box: [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)] };
    }
    return { ...p, matrix: compose(m, p.matrix ?? [1, 0, 0, 1, 0, 0]) };
  };
  return { ...carry(sel), ...(sel.more ? { more: sel.more.map(carry) } : {}) };
}

/** The selection carried along when its layer's placement goes from `from` to `to`: it stays on the same pixels. */
export function followLayer(sel: Selection, from: Transform, to: Transform): Selection {
  return transformSelection(sel, compose(placeAffine(to), invert(placeAffine(from))));
}

const sameTransform = (a: Transform, b: Transform) => a.tx === b.tx && a.ty === b.ty && a.rotation === b.rotation && a.scale_x === b.scale_x && a.scale_y === b.scale_y;
const withoutPlace = (l: Layer) => JSON.stringify({ ...l, transform: null });

/** The selection after the document changed from `prev` to `next`: when only the placement of the
 * layer `id` changed (moved, scaled, turned; or that undone), the selection goes with its pixels.
 * Anything else changing with it (its pixels redrawn in place) leaves the selection where it is. */
export function selectionAfterDoc(sel: Selection | null, prev: Doc | null, next: Doc | null, id: string | null): Selection | null {
  if (!sel || !prev || !next || !id || prev === next) return sel;
  const a = prev.layers.find((l) => l.id === id);
  const b = next.layers.find((l) => l.id === id);
  if (!a || !b || a === b || sameTransform(a.transform, b.transform)) return sel;
  if (withoutPlace(a) !== withoutPlace(b)) return sel;
  return followLayer(sel, a.transform, b.transform);
}

/** How much of a point one shape holds, 0 to 1. */
function partHas(p: Part, at: [number, number]): number {
  const [x, y] = p.matrix ? apply(invert(p.matrix), at[0], at[1]) : at;
  const [x0, y0, x1, y1] = p.box;
  if (p.shape !== "ellipse") {
    if (x < x0 || x > x1 || y < y0 || y > y1) return 0;
    return p.asset ? coverAt(p.asset, (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)) : 1;
  }
  const rx = Math.max((x1 - x0) / 2, 1e-9);
  const ry = Math.max((y1 - y0) / 2, 1e-9);
  return ((x - (x0 + x1) / 2) / rx) ** 2 + ((y - (y0 + y1) / 2) / ry) ** 2 <= 1 ? 1 : 0;
}

export const picturesOf = (sel: Selection): string[] => [sel, ...(sel.more ?? [])].flatMap((p) => p.asset ?? []);

/** Whether the pictures a selection is drawn with are here. */
export function selectionReady(sel: Selection): boolean {
  return picturesOf(sel).map(coverSettled).every(Boolean); // (each is asked for)
}

/** The most that a selection made of one picture holds anywhere, 0 to 1; 1 for any other. */
export function strongest(sel: Selection): number {
  return sel.asset && !sel.more?.length && !sel.invert ? (coverOf(sel.asset)?.strongest ?? 1) : 1;
}

/** Whether a document point is selected (half or more of it, where the selection is soft). */
export function selectionHas(sel: Selection, p: [number, number]): boolean {
  let inside = partHas(sel, p);
  for (const part of sel.more ?? []) inside = part.op === "add" ? Math.max(inside, partHas(part, p)) : inside * (1 - partHas(part, p));
  return (sel.invert ? 1 - inside : inside) >= 0.5;
}

/** The document box [x0, y0, x1, y1] the selection lies in, or null when it is inverted (it then
 * reaches everywhere). The engine's bounds() (paint/selection.py). */
export function selectionBounds(sel: Selection): [number, number, number, number] | null {
  if (sel.invert) return null;
  const xs: number[] = [];
  const ys: number[] = [];
  for (const p of [sel, ...(sel.more ?? []).filter((m) => m.op === "add")]) {
    const [x0, y0, x1, y1] = p.box;
    for (const [x, y] of [[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) {
      const [dx, dy] = p.matrix ? apply(p.matrix, x, y) : [x, y];
      xs.push(dx);
      ys.push(dy);
    }
  }
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

/** What a marquee drag from `at` does: Shift adds, Alt subtracts, a plain drag inside the selection moves it. */
export function dragMode(sel: Selection | null, at: [number, number], shift: boolean, alt: boolean, barOp: SelectionOp): SelectionOp | "move" {
  if (!sel) return "new";
  if (shift && !alt) return "add";
  if (alt && !shift) return "subtract";
  if (barOp === "new" && selectionHas(sel, at)) return "move";
  return barOp;
}

/** The selection a marquee drag from `from` to `to` leaves, in the mode it started in. Shift squares
 * and Alt centres a new shape only: when adding or subtracting they chose the mode. */
export function marqueeResult(mode: SelectionOp | "move", base: Selection | null, from: [number, number], to: [number, number], shape: SelectionShape, shift: boolean, alt: boolean): Selection | null {
  if (mode === "move") return base && moveSelection(base, to[0] - from[0], to[1] - from[1]);
  const drawn = selectionFromDrag(from, to, shape, shift && mode === "new", alt && mode === "new");
  if (!drawn) return mode === "new" ? null : base;
  return combineSelection(base, drawn, mode);
}

/** Whether two selections select the same: the engine hands back ours with its corners in order and
 * nothing it does not need (no `invert: false`, no empty `more`). */
export function sameSelection(a: Selection | null, b: Selection | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  const part = (p: Part) => [p.shape, Math.min(p.box[0], p.box[2]), Math.min(p.box[1], p.box[3]), Math.max(p.box[0], p.box[2]), Math.max(p.box[1], p.box[3]), p.matrix ?? null, p.asset ?? null];
  const form = (s: Selection) => JSON.stringify([part(s), (s.more ?? []).map((p) => [...part(p), p.op]), !!s.invert]);
  return form(a) === form(b);
}

/** The undo step a marquee drag makes. */
export function marqueeLabel(mode: SelectionOp | "move", result: Selection | null): string {
  if (mode === "new") return result ? "New selection" : "Deselect";
  return { add: "Add to selection", subtract: "Subtract from selection", move: "Move selection" }[mode];
}

/** The outlines to show while a marquee is dragged: what the drag makes, and when adding to or taking
 * from a selection also the box being dragged, so a subtraction can be seen before it is let go. */
export function marqueeOutlines(mode: SelectionOp | "move", base: Selection | null, from: [number, number], to: [number, number], shape: SelectionShape, shift: boolean, alt: boolean): Selection[] {
  const result = marqueeResult(mode, base, from, to, shape, shift, alt);
  const drawn = mode === "add" || mode === "subtract" ? selectionFromDrag(from, to, shape, false, false) : null;
  return [result, drawn].filter((s): s is Selection => !!s);
}

/** The Fill tool's command: a click fills with `colour`; a drag lays a gradient from `colour` to `second`. */
export function fillCommand(id: string, on: "layer" | "mask", fill: FillSettings, colour: string, second: string, a: [number, number], b: [number, number], selection: Selection | null) {
  const base = { op: "fill" as const, id, on, opacity: fill.opacity, ...(selection ? { selection } : {}) };
  if (fill.mode === "colour" || Math.hypot(b[0] - a[0], b[1] - a[1]) < TINY) return { ...base, colour };
  const gradient: Gradient = { kind: fill.mode, from: a, to: b, stops: fillStops(fill, on, colour, second) };
  return { ...base, gradient };
}

/** Shift on a gradient drag: the same length, turned to the nearest 15 degrees. */
export function snapAngle(from: [number, number], to: [number, number]): [number, number] {
  const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
  const step = Math.PI / 12;
  const angle = Math.round(Math.atan2(dy, dx) / step) * step;
  const length = Math.hypot(dx, dy);
  return [from[0] + Math.cos(angle) * length, from[1] + Math.sin(angle) * length];
}

type ToScreen = (x: number, y: number) => [number, number];

function tracePart(ctx: CanvasRenderingContext2D, part: Part, toScreen: ToScreen): void {
  if (part.matrix) {
    // a turned or slanted shape: its outline, carried point by point
    const [x0, y0, x1, y1] = part.box;
    const outline: [number, number][] =
      part.shape === "rect"
        ? [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        : Array.from({ length: 96 }, (_, i) => {
            const t = (i / 96) * Math.PI * 2;
            return [(x0 + x1) / 2 + ((x1 - x0) / 2) * Math.cos(t), (y0 + y1) / 2 + ((y1 - y0) / 2) * Math.sin(t)] as [number, number];
          });
    outline.forEach(([x, y], i) => {
      const [sx, sy] = toScreen(...apply(part.matrix!, x, y));
      if (i) ctx.lineTo(sx, sy);
      else ctx.moveTo(sx, sy);
    });
    ctx.closePath();
    return;
  }
  const [x0, y0] = toScreen(part.box[0], part.box[1]);
  const [x1, y1] = toScreen(part.box[2], part.box[3]);
  if (part.shape === "rect") ctx.rect(x0, y0, x1 - x0, y1 - y0);
  else ctx.ellipse((x0 + x1) / 2, (y0 + y1) / 2, Math.abs(x1 - x0) / 2, Math.abs(y1 - y0) / 2, 0, 0, Math.PI * 2);
}

/** Draw a picture over its box, from the size of it nearest the one it has on screen. */
function drawPicture(ctx: CanvasRenderingContext2D, part: Part, toScreen: ToScreen): void {
  const cover = coverOf(part.asset!);
  if (!cover) return;
  const [x0, y0, x1, y1] = part.box;
  const at = (x: number, y: number) => toScreen(...(part.matrix ? apply(part.matrix, x, y) : ([x, y] as [number, number])));
  const [o, right, down] = [at(x0, y0), at(x1, y0), at(x0, y1)];
  const across = [(right[0] - o[0]) / cover.width, (right[1] - o[1]) / cover.width];
  const along = [(down[0] - o[0]) / cover.height, (down[1] - o[1]) / cover.height];
  const base = ctx.getTransform();
  const shrink = 1 / Math.max(1e-6, Math.sqrt(Math.abs(across[0] * along[1] - across[1] * along[0]) * Math.abs(base.a * base.d - base.b * base.c)));
  const level = Math.min(cover.levels.length - 1, Math.max(0, Math.floor(Math.log2(shrink) + 1e-6)));
  ctx.save();
  ctx.transform(across[0], across[1], along[0], along[1], o[0], o[1]);
  ctx.drawImage(cover.levels[level], 0, 0, cover.width, cover.height);
  ctx.restore();
}

/** Paint on a context the size of the screen as opaque as the selection is strong: clear where nothing is selected. */
export function paintSelection(ctx: CanvasRenderingContext2D, selection: Selection, toScreen: ToScreen): void {
  const { width, height } = ctx.canvas;
  ctx.save();
  ctx.fillStyle = "white"; // theme-ok: coverage, not a UI colour
  const fill = (p: Part, mode: GlobalCompositeOperation) => {
    ctx.globalCompositeOperation = mode;
    if (p.shape === "pixels") return drawPicture(ctx, p, toScreen);
    ctx.beginPath();
    tracePart(ctx, p, toScreen);
    ctx.fill();
  };
  fill(selection, "source-over");
  for (const part of selection.more ?? []) fill(part, part.op === "add" ? "source-over" : "destination-out");
  if (selection.invert) {
    ctx.globalCompositeOperation = "xor";
    ctx.fillRect(0, 0, width, height);
  }
  ctx.restore();
}
