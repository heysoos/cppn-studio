// The marquee's selection and the Fill tool's command. A selection is a rectangle or an ellipse in
// document coordinates; the engine reads the same shape (paint/selection.py).

export type SelectionShape = "rect" | "ellipse";
type Part = { shape: SelectionShape; box: [number, number, number, number] };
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
  const part = { shape: next.shape, box: next.box, op: prev.invert ? (op === "add" ? "subtract" : "add") : op } as const;
  return { ...prev, more: [...(prev.more ?? []), part] };
}

export function invertSelection(sel: Selection): Selection {
  const { invert, ...rest } = sel;
  return invert ? rest : { ...rest, invert: true };
}

export function moveSelection(sel: Selection, dx: number, dy: number): Selection {
  const shift = <P extends Part>(p: P): P => ({ ...p, box: [p.box[0] + dx, p.box[1] + dy, p.box[2] + dx, p.box[3] + dy] });
  return { ...shift(sel), ...(sel.more ? { more: sel.more.map(shift) } : {}) };
}

function partHas(p: Part, [x, y]: [number, number]): boolean {
  const [x0, y0, x1, y1] = p.box;
  if (p.shape === "rect") return x >= x0 && x <= x1 && y >= y0 && y <= y1;
  const rx = Math.max((x1 - x0) / 2, 1e-9);
  const ry = Math.max((y1 - y0) / 2, 1e-9);
  return ((x - (x0 + x1) / 2) / rx) ** 2 + ((y - (y0 + y1) / 2) / ry) ** 2 <= 1;
}

/** Whether a document point is selected. */
export function selectionHas(sel: Selection, p: [number, number]): boolean {
  let inside = partHas(sel, p);
  for (const part of sel.more ?? []) inside = part.op === "add" ? inside || partHas(part, p) : inside && !partHas(part, p);
  return sel.invert ? !inside : inside;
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
  const [x0, y0] = toScreen(part.box[0], part.box[1]);
  const [x1, y1] = toScreen(part.box[2], part.box[3]);
  if (part.shape === "rect") ctx.rect(x0, y0, x1 - x0, y1 - y0);
  else ctx.ellipse((x0 + x1) / 2, (y0 + y1) / 2, Math.abs(x1 - x0) / 2, Math.abs(y1 - y0) / 2, 0, 0, Math.PI * 2);
}

/** Trace the outline of every shape in the selection on a 2D context, in screen coordinates. */
export function tracePath(ctx: CanvasRenderingContext2D, selection: Selection, toScreen: ToScreen): void {
  tracePart(ctx, selection, toScreen);
  for (const part of selection.more ?? []) tracePart(ctx, part, toScreen);
}

/** Paint what is selected opaque, and the rest clear, on a context the size of the screen. */
export function paintSelection(ctx: CanvasRenderingContext2D, selection: Selection, toScreen: ToScreen): void {
  const { width, height } = ctx.canvas;
  ctx.save();
  ctx.fillStyle = "white"; // theme-ok: coverage, not a UI colour
  const fill = (p: Part, mode: GlobalCompositeOperation) => {
    ctx.globalCompositeOperation = mode;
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
