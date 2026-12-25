// Decides which layer rasters to ask the engine for. A raster is reused until its render key
// changes or it no longer covers what is on screen at a useful resolution.
import { shortSide } from "../effects/space";
import { unitsOf, type Node, type ShownDoc, type Unit } from "../layers/stack";
import { isGroup } from "../layers/tree";
import type { Doc, Layer, Region } from "../protocol";

export type View = { cx: number; cy: number; zoom: number; width: number; height: number; dpr: number };
export type Rect = { x0: number; y0: number; x1: number; y1: number };
export type Cached = { key: string; region: Region };

export const PADDING = 0.12;
export const MAX_SIDE = 4096;
export const MIN_DENSITY_RATIO = 0.8;

export function canvasRect(doc: Doc): Rect {
  const aspect = doc.canvas.width_px / doc.canvas.height_px;
  return { x0: -aspect, y0: -1, x1: aspect, y1: 1 };
}

/** What effects may read: the canvas, and what was cropped off it. The twin of the engine's coords.read_region. */
export function readRect(doc: Doc): Rect {
  const c = canvasRect(doc);
  const r = doc.canvas.reach;
  return r ? { x0: Math.min(c.x0, r[0]), y0: Math.min(c.y0, r[1]), x1: Math.max(c.x1, r[2]), y1: Math.max(c.y1, r[3]) } : c;
}

/** The region of a small picture of a layer: the whole canvas in `width` by `height` pixels, and with it, at the same
 *  pixel size, what was cropped off it, which the layer's effects may read (ownLook cuts it away again). */
export function pictureRegion(doc: Doc, width: number, height: number): Region {
  const region = { ...canvasRect(doc), width, height };
  return doc.canvas.reach ? paddedRegion(region, Infinity, doc) : region;
}

export function visibleRect(view: View): Rect {
  const hw = view.width / 2 / view.zoom;
  const hh = view.height / 2 / view.zoom;
  return { x0: view.cx - hw, y0: view.cy - hh, x1: view.cx + hw, y1: view.cy + hh };
}

function intersect(a: Rect, b: Rect): Rect | null {
  const r = { x0: Math.max(a.x0, b.x0), y0: Math.max(a.y0, b.y0), x1: Math.min(a.x1, b.x1), y1: Math.min(a.y1, b.y1) };
  return r.x1 > r.x0 && r.y1 > r.y0 ? r : null;
}

/** The part of the canvas on screen, or null when none of it is. */
export function visibleCanvas(doc: Doc, view: View): Rect | null {
  if (view.width <= 0 || view.height <= 0) return null;
  return intersect(visibleRect(view), canvasRect(doc));
}

/** The region to render: the visible canvas plus padding (clipped to the canvas), at screen resolution. */
export function wantedRegion(doc: Doc, view: View): Region | null {
  const vis = visibleCanvas(doc, view);
  if (!vis) return null;
  const px = (vis.x1 - vis.x0) * PADDING;
  const py = (vis.y1 - vis.y0) * PADDING;
  const r = intersect({ x0: vis.x0 - px, y0: vis.y0 - py, x1: vis.x1 + px, y1: vis.y1 + py }, canvasRect(doc))!;
  let density = view.zoom * view.dpr;
  const longest = Math.max(r.x1 - r.x0, r.y1 - r.y0) * density;
  if (longest > MAX_SIDE) density *= MAX_SIDE / longest;
  return { ...r, width: Math.max(1, Math.round((r.x1 - r.x0) * density)), height: Math.max(1, Math.round((r.y1 - r.y0) * density)) };
}

/**
 * `region` grown by `reach` (shares of the canvas's short side, the layer's scale included) on each side, for effects
 * that read around each pixel: the twin of the engine's compositor.padded. The pixel size stays
 * the region's, and a side stops at the edge of `within`, what effects may read; an infinite reach
 * grows out to that edge. If the long side would pass `maxSide` pixels the resolution is lowered instead.
 */
export function paddedRegion(region: Region, reach: number, doc: Doc, maxSide = MAX_SIDE, within = readRect(doc)): Region {
  if (!(reach > 0)) return region;
  const dx = (region.x1 - region.x0) / region.width;
  const dy = (region.y1 - region.y0) / region.height;
  const c = within;
  const eps = 1e-6;
  const room = (inside: number, step: number) => Math.max(0, Math.floor(inside / step + eps)); // whole pixels to the canvas edge
  const avail = [room(region.x0 - c.x0, dx), room(region.y0 - c.y0, dy), room(c.x1 - region.x1, dx), room(c.y1 - region.y1, dy)];
  const n = Number.isFinite(reach) ? Math.ceil((reach * shortSide(doc.canvas)) / Math.min(dx, dy) - eps) : null;
  const [left, top, right, bottom] = avail.map((a) => (n === null ? a : Math.max(0, Math.min(n, a))));
  const big = {
    x0: region.x0 - left * dx,
    y0: region.y0 - top * dy,
    x1: region.x1 + right * dx,
    y1: region.y1 + bottom * dy,
    width: region.width + left + right,
    height: region.height + top + bottom,
  };
  const longest = Math.max(big.width, big.height);
  if (longest <= maxSide) return big;
  const k = maxSide / longest;
  return { ...big, width: Math.max(1, Math.round(big.width * k)), height: Math.max(1, Math.round(big.height * k)) };
}

/**
 * Whether a cached raster still serves: same key, it holds what is on screen (and, for a layer
 * whose effects read `reach` around each pixel, that much around it), and it is sharp enough.
 */
export function isFresh(cached: Cached | undefined, key: string, doc: Doc, view: View, reach = 0): boolean {
  if (!cached || cached.key !== key) return false;
  const vis = visibleCanvas(doc, view);
  const wanted = wantedRegion(doc, view);
  if (!vis || !wanted) return true; // nothing on screen: any raster will do
  const want = paddedRegion(wanted, reach, doc);
  // what the effects read from: the visible part grown by the reach (a share of the canvas's
  // short side, which spans 2 units), as far as the request goes
  const g = 2 * reach;
  const read = reach > 0 ? intersect({ x0: vis.x0 - g, y0: vis.y0 - g, x1: vis.x1 + g, y1: vis.y1 + g }, want)! : vis;
  const eps = 1e-9;
  const r = cached.region;
  const contains = r.x0 <= read.x0 + eps && r.y0 <= read.y0 + eps && r.x1 >= read.x1 - eps && r.y1 >= read.y1 - eps;
  const have = r.width / (r.x1 - r.x0);
  const need = want.width / (want.x1 - want.x0);
  return contains && have >= need * MIN_DENSITY_RATIO;
}

function contains(outer: Rect, inner: Rect): boolean {
  const eps = 1e-9;
  return outer.x0 <= inner.x0 + eps && outer.y0 <= inner.y0 + eps && outer.x1 >= inner.x1 - eps && outer.y1 >= inner.y1 - eps;
}

/**
 * Whether the kept picture of the whole canvas is drawn where the close-up on show does not
 * reach (after a pan, a zoom out or a wider view), as a stand-in until the new close-up arrives:
 * only while the layer is unchanged since, and only where the close-up holds less than it.
 */
export function fillsGaps(shown: Cached, whole: Cached | undefined): boolean {
  return !!whole && whole.key === shown.key && !contains(shown.region, whole.region);
}

/** A close-up that holds less than this share of what is on screen gives way to the whole picture. */
export const STAND_IN_BELOW = 0.5;

/**
 * Whether the raster about to be replaced should be kept aside: it is a finished picture of the
 * whole canvas and the new one is a close-up. Zooming back out then needs no render at all.
 */
export function keepWhole(old: { region: Region; final: boolean } | undefined, incoming: Region, doc: Doc): boolean {
  const canvas = canvasRect(doc);
  return !!old && old.final && contains(old.region, canvas) && !contains(incoming, canvas);
}

/**
 * Whether to show the kept picture of the whole canvas in place of the one on show: the layer
 * has not changed since it was made, the one on show no longer holds everything on screen, and
 * the whole one is either sharp enough for this view or covers far more of it.
 */
export function showWhole(shown: Cached | undefined, whole: Cached | undefined, key: string, doc: Doc, view: View): boolean {
  if (!whole || whole.key !== key) return false;
  const vis = visibleCanvas(doc, view);
  if (!vis) return false;
  const current = shown && shown.key === key ? shown : undefined;
  if (current && contains(current.region, vis)) return false;
  if (isFresh(whole, key, doc, view)) return true;
  const held = current ? intersect(current.region, vis) : null;
  const share = held ? ((held.x1 - held.x0) * (held.y1 - held.y0)) / ((vis.x1 - vis.x0) * (vis.y1 - vis.y0)) : 0;
  return share < STAND_IN_BELOW;
}

/**
 * Whether a layer hides everything under it wherever it is drawn: a network without an alpha
 * output fills the whole plane opaquely, and here it is drawn exactly so (fully opaque, normal
 * blend, no mask, not clipped, not a target, no effect that might change its alpha). Anything
 * less, and the layers under it still show somewhere.
 */
export function hidesBelow(layer: Layer): boolean {
  if (!layer.visible || layer.opacity < 1 || layer.blend !== "normal" || layer.mask || layer.clip || layer.target) return false;
  if (layer.effects_on && layer.effects.some((e) => e.enabled)) return false;
  return layer.kind === "cppn" && !layer.net.alpha;
}

/** The layers the canvas will show any of, top first: those under one that hides everything below are left out.
 *  A group that is drawn as one is there for its mask, before what it holds. */
export function showing(doc: ShownDoc | Layer[]): Layer[] {
  const out: Layer[] = [];
  const see = (units: Unit[]): void => {
    for (let i = units.length - 1; i >= 0; i--) {
      const { base, clipped, shape } = units[i];
      if (!base.layer.visible) continue; // and so is what is clipped to it
      const add = (node: Node) => {
        if (!node.layer.visible) return;
        out.push(node.layer);
        see(node.kids);
      };
      for (let c = clipped.length - 1; c >= 0; c--) add(clipped[c]);
      add(base);
      if (shape) add(shape);
      if (hidesBelow(base.layer)) break;
    }
  };
  see(unitsOf(Array.isArray(doc) ? ({ layers: doc } as unknown as Doc) : doc));
  return out;
}

/**
 * Whether a rough first pass of a layer should take the place of the picture on show: not when
 * that picture is of the same layer as it is now, still holds everything on screen and is at least
 * as sharp. Then the pass would only blur the screen until the sharp one comes.
 */
export function passServes(shown: Cached | undefined, key: string, incoming: Region, doc: Doc, view: View): boolean {
  if (!shown || shown.key !== key) return true;
  const vis = visibleCanvas(doc, view);
  if (!vis || !contains(shown.region, vis)) return true;
  const have = shown.region.width / (shown.region.x1 - shown.region.x0);
  const offered = incoming.width / (incoming.x1 - incoming.x0);
  return offered > have;
}

export type PlanInput = {
  doc: Doc;
  renderKeys: Record<string, string>;
  maskKeys: Record<string, string | null>;
  layers: Map<string, Cached>;
  masks: Map<string, Cached>;
  view: View;
  /** How far around the view each layer's picture is read (see reachesOf); none means 0. */
  reach?: Record<string, number>;
  /** The same for its mask. */
  maskReach?: Record<string, number>;
  /** What the canvas draws (solo and target view applied): layers it does not show, or shows
   *  under one that hides everything below, are not asked for. Without it, every visible layer is. */
  drawn?: ShownDoc;
  /** Asked for first (the selected layer); the rest go from the top down. */
  first?: string | null;
};

/** Ids of the visible layers whose raster, or mask raster, needs to be rendered. */
export function plan(input: PlanInput): { layers: string[]; masks: string[] } {
  const out = { layers: [] as string[], masks: [] as string[] };
  if (!wantedRegion(input.doc, input.view)) return out;
  const layers = input.drawn ? showing(input.drawn) : [...input.doc.layers].reverse().filter((l) => l.visible);
  const first = layers.findIndex((l) => l.id === input.first);
  if (first > 0) layers.unshift(...layers.splice(first, 1));
  for (const layer of layers) {
    const key = input.renderKeys[layer.id];
    // a group has no picture to ask for: it is made here, of its members'
    if (!isGroup(layer) && key && !isFresh(input.layers.get(layer.id), key, input.doc, input.view, input.reach?.[layer.id] ?? 0)) out.layers.push(layer.id);
    const maskKey = input.maskKeys[layer.id];
    if (layer.mask && maskKey && !isFresh(input.masks.get(layer.id), maskKey, input.doc, input.view, input.maskReach?.[layer.id] ?? 0)) out.masks.push(layer.id);
  }
  return out;
}

/** Zoom and centre that fit the whole canvas in the view with a margin. */
export function fitView(doc: Doc, width: number, height: number, margin = 48): { cx: number; cy: number; zoom: number } {
  const c = canvasRect(doc);
  const zoom = Math.max(1e-3, Math.min((width - 2 * margin) / (c.x1 - c.x0), (height - 2 * margin) / (c.y1 - c.y0)));
  return { cx: 0, cy: 0, zoom };
}

type ViewSize = { width: number; height: number };
type Place = { cx: number; cy: number; zoom: number };

/** The view once the space for it changes size (the weights drawer docks under it, a panel is
 * resized). A fitted view stays fitted, so the whole canvas shows and closing the drawer gives the
 * same view back. Any other keeps the picture where it is on screen, the space coming and going at
 * the right and bottom, as Photoshop does; but a canvas that was all showing stays all showing,
 * moved as little as can be, or fitted when it no longer can at that zoom. */
export function viewAfterResize<V extends Place>(doc: Doc, view: V, old: ViewSize, next: ViewSize): V {
  if (old.width <= 0 || old.height <= 0 || next.width <= 0 || next.height <= 0) return view;
  const fitted = fitView(doc, old.width, old.height);
  const near = (a: number, b: number) => Math.abs(a - b) <= 1e-6 * Math.max(1, Math.abs(b));
  if (near(view.zoom, fitted.zoom) && near(view.cx, fitted.cx) && near(view.cy, fitted.cy)) return { ...view, ...fitView(doc, next.width, next.height) };
  const z = view.zoom;
  const placed = { ...view, cx: view.cx + (next.width - old.width) / (2 * z), cy: view.cy + (next.height - old.height) / (2 * z) };
  const c = canvasRect(doc);
  // the canvas's edges on screen
  const edges = (v: Place, size: ViewSize) => ({
    l: size.width / 2 + (c.x0 - v.cx) * v.zoom,
    t: size.height / 2 + (c.y0 - v.cy) * v.zoom,
    r: size.width / 2 + (c.x1 - v.cx) * v.zoom,
    b: size.height / 2 + (c.y1 - v.cy) * v.zoom,
  });
  const was = edges(view, old);
  const showing = was.l >= -0.5 && was.t >= -0.5 && was.r <= old.width + 0.5 && was.b <= old.height + 0.5;
  if (!showing) return placed;
  const now = edges(placed, next);
  if (now.r - now.l > next.width + 0.5 || now.b - now.t > next.height + 0.5) return { ...view, ...fitView(doc, next.width, next.height) };
  // slide it back in, as little as needed
  const dx = now.l < 0 ? -now.l : now.r > next.width ? next.width - now.r : 0;
  const dy = now.t < 0 ? -now.t : now.b > next.height ? next.height - now.b : 0;
  return { ...placed, cx: placed.cx - dx / z, cy: placed.cy - dy / z };
}

/**
 * Which render requests are on their way, so the same picture is not asked for twice and frames
 * from a request that has been replaced are ignored. Slots are "layer:<id>" and "mask:<id>".
 */
export class RequestLedger {
  private pending = new Map<string, { key: string; region: string; req: number }>();
  private counter = 0;

  /** The request number to send for this picture, or null if the same request is already on its way. */
  want(slot: string, key: string, region: string): number | null {
    const last = this.pending.get(slot);
    if (last && last.key === key && last.region === region) return null;
    this.counter += 1;
    this.pending.set(slot, { key, region, req: this.counter });
    return this.counter;
  }

  /** Whether a frame belongs to the newest request for its slot. A final frame settles the request. */
  accepts(slot: string, req: number, final: boolean): boolean {
    if (this.pending.get(slot)?.req !== req) return false;
    if (final) this.pending.delete(slot);
    return true;
  }

  /** The engine answered that there is nothing to draw (or failed): the request is over. False when it was not the newest. */
  settle(slot: string, req: number): boolean {
    return this.pending.get(slot)?.req === req && this.pending.delete(slot);
  }

  /** Nothing sent so far will be answered (the connection dropped). */
  clear(): void {
    this.pending.clear();
  }

  /** Forget requests for layers that are no longer in the document. */
  keep(layerIds: Set<string>): void {
    for (const slot of this.pending.keys()) {
      if (!layerIds.has(slot.slice(slot.indexOf(":") + 1))) this.pending.delete(slot);
    }
  }

  get sent(): number {
    return this.counter;
  }
}
