// A text layer's shape: reshaping a paragraph box (the text reflows, its size stays), scaling the
// whole layer (glyphs, stroke and box together), and turning point text into paragraph text and
// back. Every result keeps the picture where it was, apart from what the gesture changes.
//
// Handles are numbered as on screen: corners top-left, top-right, bottom-right, bottom-left, then
// the middles of the top, right, bottom and left edges.
import type { TextLayer, TextProps, Transform } from "../protocol";
import { apply } from "../gl/affine";
import { textToDoc } from "./geometry";
import type { Layout } from "./layout";

export type Mods = { shift?: boolean; alt?: boolean };
type Ext = [number, number, number, number];

const MIN_BOX = 4; // text pixels
const LIMITS = { size: 10_000, leading: 100_000, baseline: 100_000, stroke_width: 1000 }; // as the engine checks

export function sides(h: number) {
  return { left: h === 0 || h === 3 || h === 7, right: h === 1 || h === 2 || h === 5, top: h === 0 || h === 1 || h === 4, bottom: h === 2 || h === 3 || h === 6 };
}

/** The eight handles of an extent, in handle order. */
export function handlePoints([x0, y0, x1, y1]: Ext): [number, number][] {
  const [mx, my] = [(x0 + x1) / 2, (y0 + y1) / 2];
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [mx, y0], [x1, my], [mx, y1], [x0, my]];
}

/** A box handle dragged by (dx, dy) text pixels: the new box, and where its top-left corner now is. */
export function reshapeBox(handle: number, box: [number, number], dx: number, dy: number, mods: Mods): { box: [number, number]; at: [number, number] } {
  const { left, right, top, bottom } = sides(handle);
  const k = mods.alt ? 2 : 1;
  let w = box[0] + k * (right ? dx : left ? -dx : 0);
  let h = box[1] + k * (bottom ? dy : top ? -dy : 0);
  if (mods.shift) {
    // the side that moved most leads; the other keeps the proportions
    const fw = w / box[0];
    const fh = h / box[1];
    const horizontal = left || right;
    const vertical = top || bottom;
    const f = horizontal && vertical ? (Math.abs(fw - 1) >= Math.abs(fh - 1) ? fw : fh) : horizontal ? fw : fh;
    [w, h] = [box[0] * f, box[1] * f];
  }
  const f = Math.max(MIN_BOX / w, MIN_BOX / h, 1);
  if (mods.shift) [w, h] = [w * f, h * f];
  else [w, h] = [Math.max(MIN_BOX, w), Math.max(MIN_BOX, h)];
  // an axis with no edge grabbed, resized by Shift, grows about its middle; so does any with Alt
  const place = (old: number, size: number, low: boolean, high: boolean) => (mods.alt || (!low && !high) ? (old - size) / 2 : low ? old - size : 0);
  return { box: [w, h], at: [place(box[0], w, left, right) + 0, place(box[1], h, top, bottom) + 0] };
}

/** How much a handle dragged by (dx, dy) scales an extent, measured along the line from the point
 * that stays put (the opposite handle, or the centre with Alt) through the handle. */
export function scaleFactor(handle: number, ext: Ext, dx: number, dy: number, alt: boolean): { s: number; anchor: [number, number] } {
  const pts = handlePoints(ext);
  const opposite = [2, 3, 0, 1, 6, 7, 4, 5][handle];
  const anchor: [number, number] = alt ? [(ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2] : pts[opposite];
  const [hx, hy] = pts[handle];
  const [ux, uy] = [hx - anchor[0], hy - anchor[1]];
  const along = ((hx + dx - anchor[0]) * ux + (hy + dy - anchor[1]) * uy) / (ux * ux + uy * uy || 1e-12);
  return { s: Math.max(0.01, along), anchor };
}

/** The props that scale with the type, times s; null when the engine would refuse them. */
function scaleProps(l: Pick<TextProps, "size" | "leading" | "box" | "stroke_width" | "baseline">, s: number): Partial<TextProps> | null {
  const out: Partial<TextProps> = { size: l.size * s };
  if (l.leading !== null) out.leading = l.leading * s;
  if (l.box) out.box = [l.box[0] * s, l.box[1] * s];
  if (l.stroke_width) out.stroke_width = l.stroke_width * s;
  if (l.baseline) out.baseline = l.baseline * s;
  const ok = out.size! <= LIMITS.size && (out.leading ?? 0) <= LIMITS.leading && Math.abs(out.baseline ?? 0) <= LIMITS.baseline && (out.stroke_width ?? 0) <= LIMITS.stroke_width;
  return ok ? out : null;
}

/** The transform with its origin moved to text point (x, y). */
export function movedTo(t: Transform, unit: number, x: number, y: number): Transform {
  const [tx, ty] = apply(textToDoc(t, unit), x, y);
  return { ...t, tx, ty };
}

/** The whole layer scaled by s about a text point: baked into the type (so the Character bar shows
 * the real size) when the engine allows it, else kept in the layer's transform. */
export function scaled(l: TextLayer, s: number, anchor: [number, number], unit: number): { props: Partial<TextProps>; transform: Transform } {
  const moved = movedTo(l.transform, unit, (1 - s) * anchor[0], (1 - s) * anchor[1]);
  const props = scaleProps(l, s);
  return props ? { props, transform: moved } : { props: {}, transform: { ...moved, scale_x: l.transform.scale_x * s, scale_y: l.transform.scale_y * s } };
}

/** A layer scaled by its transform (the transform box) with the scale moved into
 * the type; null when there is nothing to move or it cannot be. A stretch or a flip stays in the
 * transform: the type has no place for it. */
export function bakeScale(l: TextLayer): { props: Partial<TextProps>; transform: Transform } | null {
  const { scale_x: sx, scale_y: sy } = l.transform;
  if (Math.abs(sx - sy) > 1e-9 * Math.abs(sx) || sx <= 0) return null;
  if (Math.abs(sx - 1) < 1e-12) return null;
  const props = scaleProps(l, sx);
  return props ? { props, transform: { ...l.transform, scale_x: 1, scale_y: 1 } } : null;
}

/** The box height that shows every line. */
export const fitHeight = (lay: Layout) => lay.fit;

/** Point text into paragraph text: a box just wide and tall enough, the lines where they were. */
export function toParagraph(l: TextLayer, lay: Layout, unit: number): { props: Partial<TextProps>; transform: Transform } {
  const w = Math.max(...lay.lines.map((x) => x.width)) + 1;
  const ox = l.align === "center" ? -w / 2 : l.align === "right" ? -w : 0;
  return { props: { box: [w, Math.max(lay.fit, MIN_BOX)] }, transform: movedTo(l.transform, unit, ox, -lay.ascent) };
}

/** Paragraph text into point text: each line the box made becomes a line of its own (hidden ones
 * too), the first baseline where it was. */
export function toPoint(l: TextLayer, lay: Layout, unit: number): { props: Partial<TextProps>; transform: Transform } {
  const chars = Array.from(l.text);
  const text = lay.lines
    .map((x) => {
      const part = chars.slice(x.start, x.end).join("");
      const wrapped = x.end < chars.length && chars[x.end] !== "\n";
      return wrapped ? part.replace(/ +$/, "") : part;
    })
    .join("\n");
  const w = l.box ? l.box[0] : 0;
  const ox = l.align === "center" ? w / 2 : l.align === "right" ? w : 0;
  return { props: { text, box: null }, transform: movedTo(l.transform, unit, ox, lay.lines[0].y) };
}

/** The text layer whose frame and handles show on the canvas: only the one being edited. A layer
 * that is merely selected shows none (the transform box, Ctrl+T, is how it is scaled). */
export function shapeTarget<L>({ editing }: { editing: L | null; selected: L | null }): L | null {
  return editing;
}
