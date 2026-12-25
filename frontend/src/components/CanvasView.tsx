// The live canvas: WebGL composite, a 2D overlay for the frame and crop marks, pointer tools,
// and the loop that asks the engine for rasters once things have settled.
import { isSoloing, soloDoc, beforeEffect } from "../solo";
import { shownDoc } from "../targetView";
import { useEffect, useRef } from "react";
import { Compositor, parseHex, type Chrome, type Mark } from "../gl/compositor";
import { describe as describeTarget, isTextEntry, noSpaces, space } from "../input/keys";
import { onFrame, onMessage, send } from "../net/socket";
import type { Command, Doc, Frame, Layer, Region } from "../protocol";
import { fitView, paddedRegion, passServes, plan, RequestLedger, wantedRegion, type View } from "../render/scheduler";
import { placeHeld, putBack, takeHold, type Held } from "../layers/placing";
import { reachesOf } from "../layers/stack";
import { groupsAround, isGroup, orderOf } from "../layers/tree";
import { Hold, swapped, type Shown } from "../render/hold";
import { holdsAll } from "../render/strokes";
import { timings } from "../render/timing";
import { copyLayers, dropCopies, selectAll } from "../actions";
import { lockMove, type Copy, type GroupMove } from "../multi";
import { clickPick, layerUnder } from "../pick";
import { rememberColours } from "../state/recent";
import { toolCursor } from "../cursors";
import { boxAround, contentExtent, cursorFor, grabAt, handles, inside as insideBox, layerBox, ShownExtents, stretchAt, strokeExtent, turnTo, cutBox, maskExtent, type Box, type Extent } from "../transformBox";
import { LoupeChip } from "../palette/ColourPicker";
import { overBackground, paintDropper, setCanvasReader, showLoupe, withinView, type CanvasReader } from "../palette/eyedropper";
import { copySource, heldByMerge, marks, mergeGroups, newGestureId, paints, selectedLayer, useApp, type AppState, type Brush, type Eyedropper } from "../state/store";
import { changesColours, strokeCommand } from "../state/brush";
import { dragMode, fillCommand, fillStops, snapAngle, marqueeLabel, marqueeOutlines, marqueeResult, paintSelection, selectionBounds, selectionFromDrag, selectionReady, type Selection, type SelectionOp } from "../state/selection";
import { quickErases } from "../state/quick";
import { holdEvent } from "../input/gate";
import { holding, selectionPending, whenSelected } from "../state/selecting";
import { onCover } from "../render/covers";
import { QuickMask, type QuickStroke } from "../render/quickMask";
import { Ants, MARCH_MS } from "../render/ants";
import { clearedOn, onClearing } from "../render/clearing";
import { Stamper, type Box as TipBox } from "../render/tips";
import { brushTarget, isRaster, strokeWhere } from "../layers/kinds";
import { attachPreview, holdFrame } from "../text/preview";
import { typeOwns } from "../text/keys";
import { TextOverlay, textBox } from "../text/TextOverlay";
import { CanvasBox } from "../canvasBox/CanvasBox";

/** How near (screen pixels) a Move-tool click must come to a pixel or image layer's pixels to pick it. */
const PICK_REACH = 4;
/** How far (screen pixels) an Alt-drag goes before it makes its copy: a click makes none. */
const COPY_AFTER = 3;

function cssColour(name: string): [number, number, number] {
  const probe = document.createElement("span");
  probe.style.color = `var(${name})`;
  document.body.appendChild(probe);
  const rgb = getComputedStyle(probe).color.match(/[\d.]+/g)!.slice(0, 3).map((v) => Number(v) / 255);
  probe.remove();
  return rgb as [number, number, number];
}

// Each image's size and the part of it that is not transparent, for the transform box. A painted
// layer gets a new image with every stroke, so an image's entry never goes stale.
const imageInfo = new Map<string, { width: number; height: number; content: [number, number, number, number] | null } | "asking">();

type RasterLayer = Extract<Layer, { asset: string }>;

/** Ask what a layer's image shows, once. `ready` is called when the answer arrives. */
function askInfo({ asset }: RasterLayer, ready: () => void): void {
  if (!asset || imageInfo.has(asset)) return;
  imageInfo.set(asset, "asking");
  fetch(`/api/assets/${asset}/info`)
    .then((r) => r.json())
    .then((i) => imageInfo.set(asset, { width: i.width, height: i.height, content: i.content ?? null }))
    .catch(() => imageInfo.delete(asset))
    .finally(ready);
}

const extents = new ShownExtents<RasterLayer>((layer) => {
  if (!layer.asset) return null; // just made here: nothing on it yet
  const info = imageInfo.get(layer.asset);
  const { doc } = useApp.getState();
  if (!info || info === "asking" || !doc) return undefined;
  return info.content && contentExtent(info.width, info.height, doc.canvas.width_px / doc.canvas.height_px, info.content, layer.frame);
});

/** The layers in a group that its transform box goes around: those shown, but not what is clipped to another, which
 *  shows only there; when that leaves none, all of them. */
function framed(group: Layer): Layer[] {
  const order = orderOf(useApp.getState().doc?.layers ?? []);
  const inside = (id: string): Layer[] =>
    order.of(id).flatMap((l, n) => (!l.visible || (l.clip && n > 0) ? [] : isGroup(l) ? inside(l.id) : [l]));
  const shown = inside(group.id);
  return shown.length ? shown : order.flat(group.id).filter((l) => !isGroup(l));
}

// The box around what each mask's image shows, by the image and how it is read; and, for while that of a new image
// is on its way, the last one known of each layer's mask.
const maskInfo = new Map<string, { width: number; height: number; content: Extent | null } | "asking">();
const lastMask = new Map<string, { width: number; height: number; content: Extent | null }>();

/** What a layer's mask lets show, in the layer's frame; null when that is all of it, or not known. */
function maskedTo({ id, mask }: Layer, aspect: number, ready: () => void): Extent | null {
  if (!mask || mask.layer || !mask.linked || !mask.asset) return null;
  const read = `${mask.asset}/info?mask=${mask.channel}&invert=${mask.invert}`;
  if (!maskInfo.has(read)) {
    maskInfo.set(read, "asking");
    fetch(`/api/assets/${read}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error("no such image"))))
      .then((i) => maskInfo.set(read, { width: i.width, height: i.height, content: i.content ?? null }))
      .catch(() => maskInfo.delete(read))
      .finally(ready);
  }
  const known = maskInfo.get(read);
  const info = known && known !== "asking" ? known : lastMask.get(id);
  if (!info) return null;
  lastMask.set(id, info);
  return info.content && maskExtent(contentExtent(info.width, info.height, aspect, null), info.content, mask);
}

/** The transform box of a layer: around what it shows; a group's around all that is in it, square to how the group
 *  has been turned. `ready` is called when a missing size arrives. */
function boxFor(layer: Layer, aspect: number, ready: () => void): Box {
  if (isGroup(layer)) return boxAround(layer.transform, framed(layer).map((l) => boxFor(l, aspect, ready))) ?? layerBox(layer.transform, aspect, [0, 0, 0, 0]);
  const on = maskedTo(layer, aspect, ready);
  const held = heldBox(layer, aspect, ready);
  return on ? cutBox(layer.transform, held, on) : held;
}

/** The box around what a layer holds, whatever its mask hides. */
function heldBox(layer: Layer, aspect: number, ready: () => void): Box {
  if (layer.kind === "text") return textBox(layer, ready) ?? layerBox(layer.transform, aspect);
  if (!isRaster(layer)) return layerBox(layer.transform, aspect);
  askInfo(layer, ready);
  const shown = extents.of(layer, useApp.getState().lastAck);
  const info = imageInfo.get(layer.asset);
  if (shown || !info || info === "asking") return layerBox(layer.transform, aspect, shown ?? undefined);
  return layerBox(layer.transform, aspect, contentExtent(info.width, info.height, aspect, info.content, layer.frame)); // all clear: its whole frame
}

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function currentView(): View {
  const { viewport, viewSize } = useApp.getState();
  return { ...viewport, width: viewSize.width, height: viewSize.height, dpr: window.devicePixelRatio || 1 };
}

/** A brush stroke being drawn, in document coordinates; `stamper` stamps its dabs in canvas pixels. */
type Stroke = { brush: Brush; tool: "brush" | "eraser"; on: "mask" | "layer"; id: string; above?: string; gesture?: string; seed: number; points: [number, number][]; last: [number, number]; stamper: Stamper; selection: Selection | null };

/** Copy part of a stroke's coverage into the canvas the compositor reads it from (grey, in the red channel). */
function showCoverage(canvas: HTMLCanvasElement, stamper: Stamper, box: TipBox): void {
  const width = box.x1 - box.x0;
  const height = box.y1 - box.y0;
  if (width <= 0 || height <= 0) return;
  const image = new ImageData(width, height);
  const grey = new Uint32Array(image.data.buffer); // a pixel at a time
  for (let y = 0; y < height; y++) {
    for (let x = 0, i = (box.y0 + y) * stamper.width + box.x0, k = y * width; x < width; x++, i++, k++) {
      grey[k] = 0xff000000 | (Math.round(stamper.at(i) * 255) * 0x010101);
    }
  }
  canvas.getContext("2d")!.putImageData(image, box.x0, box.y0);
}

/** A gradient shown on the overlay while it is dragged. */
type FillLook = { kind: "linear" | "radial"; stops: [number, string][]; opacity: number; line: [[number, number], [number, number]]; selection: Selection | null };

function gradientOn(ctx: CanvasRenderingContext2D, kind: FillLook["kind"], stops: [number, string][], [ax, ay]: [number, number], [bx, by]: [number, number]): CanvasGradient {
  const paint = kind === "linear" ? ctx.createLinearGradient(ax, ay, bx, by) : ctx.createRadialGradient(ax, ay, 0, ax, ay, Math.max(1, Math.hypot(bx - ax, by - ay)));
  for (const [at, colour] of stops) paint.addColorStop(Math.min(1, Math.max(0, at)), colour);
  return paint;
}

/** What a fill or a clear puts on the part of the document in `region`: a sheet of coverage (the selection, white
 *  on black; all of it without one) and, for a fill, one of its colours. */
function areaMark(region: Region, selection: Selection | null, mode: Mark["mode"], fill?: { kind: FillLook["kind"]; stops: [number, string][]; opacity: number; line: FillLook["line"] }): Mark {
  const { width, height } = region;
  const at = (x: number, y: number): [number, number] => [((x - region.x0) / (region.x1 - region.x0)) * width, ((y - region.y0) / (region.y1 - region.y0)) * height];
  const sheet = () => {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [width, height];
    return canvas.getContext("2d")!;
  };
  const cover = sheet();
  if (selection) {
    paintSelection(cover, selection, at);
    cover.globalCompositeOperation = "destination-over";
  }
  cover.fillStyle = selection ? "black" : "white"; // theme-ok: coverage, not a UI colour
  cover.fillRect(0, 0, width, height);
  const colours = fill && sheet();
  if (fill && colours) {
    colours.fillStyle = gradientOn(colours, fill.kind, fill.stops, at(...fill.line[0]), at(...fill.line[1]));
    colours.fillRect(0, 0, width, height);
  }
  const window = { cx: (region.x0 + region.x1) / 2, cy: (region.y0 + region.y1) / 2, halfX: (region.x1 - region.x0) / 2, halfY: (region.y1 - region.y0) / 2 };
  return { mode, opacity: fill?.opacity ?? 1, value: 0, colour: [0, 0, 0], cover: cover.canvas, colours: colours?.canvas, window };
}

function drawOverlay(canvas: HTMLCanvasElement, doc: Doc, view: View, paint: { hover: [number, number] | null; brush: Brush | null }, show: { box: Box | null; line: [[number, number], [number, number]] | null; gradient?: FillLook | null }): void {
  const ctx = canvas.getContext("2d")!;
  const dpr = view.dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, view.width, view.height);
  const aspect = doc.canvas.width_px / doc.canvas.height_px;
  const toScreen = (x: number, y: number): [number, number] => [view.width / 2 + (x - view.cx) * view.zoom, view.height / 2 + (y - view.cy) * view.zoom];
  const [left, top] = toScreen(-aspect, -1);
  const [right, bottom] = toScreen(aspect, 1);

  // print crop marks at the corners of the document
  ctx.strokeStyle = cssVar("--c-ink-dim");
  ctx.lineWidth = 1;
  const gap = 6;
  const len = 14;
  ctx.beginPath();
  for (const [x, sx] of [[left, -1], [right, 1]] as const) {
    for (const [y, sy] of [[top, -1], [bottom, 1]] as const) {
      ctx.moveTo(Math.round(x) + 0.5, y + sy * gap);
      ctx.lineTo(Math.round(x) + 0.5, y + sy * (gap + len));
      ctx.moveTo(x + sx * gap, Math.round(y) + 0.5);
      ctx.lineTo(x + sx * (gap + len), Math.round(y) + 0.5);
    }
  }
  ctx.stroke();

  const { hover, brush } = paint;
  if (brush && hover) {
    // the brush: its tip's outline at full size, and inside it where the softening starts
    const [hx, hy] = toScreen(hover[0], hover[1]);
    const r = (brush.size / 2) * view.zoom;
    const turn = brush.shape === "spatter" ? 0 : (brush.angle * Math.PI) / 180;
    const across = brush.shape === "spatter" ? 1 : brush.roundness;
    ctx.lineWidth = 1;
    ctx.strokeStyle = cssVar("--c-ink");
    ctx.beginPath();
    ctx.ellipse(hx, hy, Math.max(1.5, r), Math.max(1.5, r * across), turn, 0, Math.PI * 2);
    ctx.stroke();
    if (brush.hardness < 0.95 && r * brush.hardness * across > 2) {
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.ellipse(hx, hy, r * brush.hardness, r * brush.hardness * across, turn, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  if (show.box) {
    // transform mode: a frame around what the layer shows, with a handle at each corner and edge
    const corners = show.box.corners.map(([x, y]) => toScreen(x, y));
    ctx.strokeStyle = cssVar("--c-accent");
    ctx.lineWidth = 1;
    ctx.beginPath();
    corners.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.stroke();
    ctx.fillStyle = cssVar("--c-well");
    for (const [x, y] of handles(show.box).map(([hx, hy]) => toScreen(hx, hy))) {
      ctx.fillRect(x - 4, y - 4, 8, 8);
      ctx.strokeRect(x - 4, y - 4, 8, 8);
    }
  }

  if (show.gradient) {
    // the fill as it will land, over the canvas or the selection
    const g = show.gradient;
    const paint = gradientOn(ctx, g.kind, g.stops, toScreen(...g.line[0]), toScreen(...g.line[1]));
    const area = document.createElement("canvas");
    [area.width, area.height] = [canvas.width, canvas.height];
    const actx = area.getContext("2d")!;
    actx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // a fill never reaches past the document, even with an inverted selection
    actx.beginPath();
    actx.rect(left, top, right - left, bottom - top);
    actx.clip();
    if (g.selection) paintSelection(actx, g.selection, toScreen);
    else {
      actx.fillStyle = "white"; // theme-ok: coverage, not a UI colour
      actx.fillRect(left, top, right - left, bottom - top);
    }
    actx.globalCompositeOperation = "source-in";
    actx.fillStyle = paint;
    actx.fillRect(0, 0, view.width, view.height);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = g.opacity;
    ctx.drawImage(area, 0, 0);
    ctx.restore();
  }

  if (show.line) {
    // a gradient being dragged out: from its first colour to its second
    const [[ax, ay], [bx, by]] = show.line.map(([x, y]) => toScreen(x, y));
    ctx.strokeStyle = cssVar("--c-accent");
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.fillStyle = cssVar("--c-well");
    for (const [x, y] of [[ax, ay], [bx, by]]) {
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}

export function CanvasView() {
  const wrapRef = useRef<HTMLDivElement>(null);
  const glRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const antsRef = useRef<HTMLCanvasElement>(null);
  const quickRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const wrap = wrapRef.current!;
    const glCanvas = glRef.current!;
    const overlay = overlayRef.current!;
    const antsCanvas = antsRef.current!;
    const quickMask = new QuickMask(quickRef.current!);
    let quickStroke: { stroke: QuickStroke; stamper: Stamper; last: [number, number] } | null = null; // a stroke being painted in Quick mask
    let compositor: Compositor;
    try {
      compositor = new Compositor(glCanvas);
    } catch (error) {
      useApp.getState().notify(`The canvas could not start: ${(error as Error).message}`, "error");
      return;
    }
    let chrome: Chrome = { well: cssColour("--c-well"), checkA: cssColour("--c-check-a"), checkB: cssColour("--c-check-b") };
    const ledger = new RequestLedger();
    let dirty = true;
    let hold: Hold | null = null; // after a merge: what is drawn until the new pictures are here
    /** What the canvas draws from: the document, or while a hold lasts what stands in for it. */
    const scene = (state: AppState): Shown => (hold ? hold.shown(state as Shown) : (state as Shown));
    /** The layers of it that show. */
    const shownOf = ({ doc, solo }: Shown, state: AppState): Doc => (isSoloing(doc, solo) ? soloDoc(doc, solo) : shownDoc(doc, state.targetView));
    const offPreview = attachPreview({ compositor, invalidate: () => invalidate(), view: currentView }); // text drawn in the page while it is typed
    let stroke: Stroke | null = null;
    const strokeCanvas = document.createElement("canvas"); // the stroke's coverage, in screen pixels
    /** A point in the document, in the stroke canvas's pixels. */
    const toDevice = (px: number, py: number): [number, number] => {
      const view = currentView();
      return [(view.width / 2 + (px - view.cx) * view.zoom) * view.dpr, (view.height / 2 + (py - view.cy) * view.zoom) * view.dpr];
    };
    /** Black out what a stroke covers outside the selection, in a box of the stroke canvas. */
    let selectionMask: { key: Selection; view: string; canvas: HTMLCanvasElement } | null = null;
    const clipToSelection = (box: TipBox, selection: Selection) => {
      const viewKey = `${JSON.stringify(currentView())} ${strokeCanvas.width}x${strokeCanvas.height}`;
      if (selectionMask?.key !== selection || selectionMask.view !== viewKey) {
        // black where nothing is selected, clear where it is: laid over the stroke's coverage
        const canvas = selectionMask?.canvas ?? document.createElement("canvas");
        [canvas.width, canvas.height] = [strokeCanvas.width, strokeCanvas.height];
        const mctx = canvas.getContext("2d")!;
        mctx.fillStyle = "black"; // theme-ok: coverage, not a UI colour
        mctx.fillRect(0, 0, canvas.width, canvas.height);
        const held = document.createElement("canvas");
        [held.width, held.height] = [canvas.width, canvas.height];
        paintSelection(held.getContext("2d")!, selection, toDevice);
        mctx.globalCompositeOperation = "destination-out";
        mctx.drawImage(held, 0, 0);
        selectionMask = { key: selection, view: viewKey, canvas };
      }
      const ctx = strokeCanvas.getContext("2d")!;
      const [w, h] = [box.x1 - box.x0, box.y1 - box.y0];
      if (w > 0 && h > 0) ctx.drawImage(selectionMask.canvas, box.x0, box.y0, w, h, box.x0, box.y0, w, h);
    };
    /** Show the dabs stamped since last time. */
    const showFresh = () => {
      const fresh = stroke?.stamper.takeFresh();
      if (!stroke || !fresh) return;
      showCoverage(strokeCanvas, stroke.stamper, fresh);
      if (stroke.selection) clipToSelection(fresh, stroke.selection);
      if (compositor.stroke) compositor.stroke.dirty = true;
      invalidate();
    };
    // Strokes that were sent and are not in the engine's pictures yet are on the canvas's own (see Compositor.mark).
    let markedAt = 0; // when the oldest of them was sent
    let strokeDown = 0; // when the stroke being drawn began, until it is first on screen
    /** The transform box takes in what was just painted through `points` on a layer's pixels. */
    const inked = (id: string, points: [number, number][], radius: number) => {
      const { doc, lastSeq, lastAck } = useApp.getState();
      const layer = doc?.layers.find((l) => l.id === id);
      if (!doc || !layer || !isRaster(layer)) return;
      if (extents.of(layer, lastAck) === undefined) askInfo(layer, invalidate); // the box is this image's and the stroke's
      extents.grow(layer, lastSeq, lastAck, strokeExtent(layer.transform, points, radius, doc.canvas.width_px / doc.canvas.height_px));
    };
    /** Put a stroke, fill or clear just sent on the layer's picture, or its mask's. */
    const mark = (kind: "layer" | "mask", id: string, make: (region: Region) => Mark) => {
      const state = useApp.getState();
      if (!state.doc) return;
      const seq = state.lastSeq;
      if (hold?.now.has(id)) {
        hold.struck(seq);
        compositor.mark(kind, hold.standIn(id), hold.doc, currentView(), seq, undefined, make);
        pictures += 1;
        return invalidate();
      }
      const known = state.lastAck >= seq - 1; // nothing else is on its way: the keys are those from before it
      if (compositor.ahead(kind, id) === undefined) markedAt = performance.now();
      compositor.mark(kind, id, state.doc, currentView(), seq, known ? (kind === "mask" ? state.maskKeys : state.renderKeys)[id] : undefined, make);
      pictures += 1;
      invalidate();
    };
    /** Whether a picture from the engine may be shown. One from before the last waiting stroke would show the layer without it. */
    const settles = (kind: "mask" | "layer", frame: Frame): boolean => {
      const { layer, key } = frame.header;
      const seq = compositor.ahead(kind, layer);
      if (seq === undefined) return true;
      const state = useApp.getState();
      if (!holdsAll(seq, key, state.lastAck, (kind === "mask" ? state.maskKeys : state.renderKeys)[layer])) return false;
      timings.add({ what: "stroke-settled", layer, ms: performance.now() - markedAt });
      return true;
    };
    let hover: [number, number] | null = null;
    // a marquee or fill drag in progress: where it started and where it is
    let draft: { tool: "marquee" | "fill"; from: [number, number]; to: [number, number]; mode?: SelectionOp | "move"; base?: Selection | null } | null = null;
    let frameHandle = 0;
    let pumpTimer = 0;
    const dressed = new Set<string>(); // the copies given their source's pictures

    // The selection's outline: marching ants once it is made, standing still while a marquee is dragged.
    const ants = new Ants();
    const boxAnts = new Ants(); // the box being dragged when adding to or taking from a selection
    let antsInk = { dark: cssColour("--c-well"), light: cssColour("--c-ink") };
    let antsPhase = 0;
    let marchTimer = 0;
    const stopMarch = () => {
      window.clearInterval(marchTimer);
      marchTimer = 0;
    };
    let outlined: Selection | null = null;
    /** The selection to outline: the one before while the picture of a new one is on its way. */
    const drawable = (selection: Selection | null) => (!selection || selectionReady(selection) ? (outlined = selection) : outlined);
    /** Draw the outlines of `dragged` (a marquee being dragged: what it makes, and the box itself) or else of the selection. */
    const paintAnts = (dragged: Selection[] | null) => {
      const state = useApp.getState();
      const view = currentView();
      const ctx = antsCanvas.getContext("2d")!;
      ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
      ctx.clearRect(0, 0, view.width, view.height);
      const [shown, box] = draft?.tool === "marquee" ? (dragged ?? []) : [state.quick ? null : drawable(state.selection)];
      if (!shown || !state.doc) return stopMarch();
      const aspect = state.doc.canvas.width_px / state.doc.canvas.height_px;
      const toScreen = (x: number, y: number): [number, number] => [view.width / 2 + (x - view.cx) * view.zoom, view.height / 2 + (y - view.cy) * view.zoom];
      const [left, top] = toScreen(-aspect, -1);
      const [right, bottom] = toScreen(aspect, 1);
      const byte = (c: [number, number, number]) => c.map((v) => Math.round(v * 255)) as [number, number, number];
      const screen = { ...view, key: JSON.stringify(view) };
      ants.draw(ctx, shown, screen, [left, top, right, bottom], toScreen, antsPhase, byte(antsInk.dark), byte(antsInk.light));
      if (box) boxAnts.draw(ctx, box, screen, [left, top, right, bottom], toScreen, antsPhase, byte(antsInk.dark), byte(antsInk.light));
      if (draft?.tool === "marquee") stopMarch();
      else if (!marchTimer)
        marchTimer = window.setInterval(() => {
          antsPhase += 1;
          if (!draft) paintAnts(null);
        }, MARCH_MS);
    };

    const invalidate = () => {
      dirty = true;
      if (!frameHandle) frameHandle = requestAnimationFrame(paint);
    };

    /** The layers and masks the view needs a picture of, going by the pictures `cached` and these keys. */
    const missing = (state: AppState, view: View, cached: ReturnType<Compositor["cached"]>, keys: Pick<Shown, "renderKeys" | "maskKeys">) => {
      const doc = state.doc!;
      // a layer whose effects read around each pixel is rendered that much wider, so they show no seams
      // (and so is all that a group with such effects holds)
      const { layer: reach, mask: maskReach } = reachesOf(doc.layers, state.effectCatalogue);
      // only what the canvas shows: nothing under a layer that hides all below it; the selected layer first
      const maskOnly = state.maskView && doc.layers.some((l) => l.id === state.maskView);
      const drawn = maskOnly ? undefined : shownOf(state as Shown, state);
      return { reach, maskReach, ...plan({ doc: soloDoc(doc, state.solo), drawn, first: state.selectedId, renderKeys: keys.renderKeys, maskKeys: keys.maskKeys, view, reach, maskReach, ...cached }) };
    };
    /** Go over to the new layers' pictures once they are all here, but not under a stroke. */
    const swapIn = (state: AppState, view: View) => {
      if (!hold || !wantedRegion(state.doc!, view) || (compositor.stroke && hold.was.includes(compositor.stroke.layer))) return;
      const cached = hold.cached(compositor.cached());
      if (!hold.over(state as Shown, (keys) => missing(state, view, cached, keys))) return;
      const { was, now } = hold;
      const { layers, masks } = hold.taken();
      hold = null;
      compositor.drop([...was, ...now]);
      for (const frame of layers) compositor.setLayerFrame(frame, state.doc!);
      for (const frame of masks) compositor.setMaskFrame(frame, state.doc!);
      pictures += 1;
    };

    const paint = () => {
      frameHandle = 0;
      if (!dirty) return;
      dirty = false;
      const state = useApp.getState();
      if (!state.doc || state.viewSize.width === 0) return;
      const view = currentView();
      swapIn(state, view);
      const shown = scene(state);
      compositor.settle(shown.doc, view, shown.renderKeys, shown.maskKeys);
      const layer = selectedLayer(state);
      const brush = paints(state.tool) && (layer || state.quick) ? state.brush : null;
      const onMask = brush && layer && !state.quick && brushTarget(layer, brush.on) === "mask";
      compositor.maskOnly = state.maskView && shown.doc.layers.some((l) => l.id === state.maskView) ? state.maskView : null;
      compositor.overlay = onMask && state.maskOverlay ? layer!.id : null;
      compositor.setEffectCatalogue(state.effectCatalogue);
      const drawn = compositor.maskOnly ? shown.doc : shownOf(shown, state);
      timings.time("composite", () => compositor.draw(drawn, view, chrome, timings.on), { n: drawn.layers.length });
      if (strokeDown && compositor.stroke) {
        timings.add({ what: "stroke-shown", ms: performance.now() - strokeDown, layer: compositor.stroke.layer });
        strokeDown = 0;
      }
      const transforming = state.transforming && !!layer && !brush;
      const box = transforming ? boxFor(layer!, state.doc.canvas.width_px / state.doc.canvas.height_px, invalidate) : null;
      const inQuick = draft?.tool === "marquee" && !!state.quick; // the mask is shown already: only the box is drawn
      const marquee = inQuick ? [selectionFromDrag(draft!.from, draft!.to, state.marqueeShape, false, false)].filter((s) => s !== null) : draft?.tool === "marquee" ? marqueeOutlines(draft.mode ?? "new", draft.base ?? null, draft.from, draft.to, state.marqueeShape, shiftHeld, altHeld) : null;
      const line = draft?.tool === "fill" && state.fill.mode !== "colour" ? ([draft.from, draft.to] as [[number, number], [number, number]]) : null;
      const onMaskFill = draft?.tool === "fill" && state.brush.on === "mask" && layer && brushTarget(layer, "mask") === "mask";
      const [hideC, showC] = ["#000000", "#ffffff"]; // theme-ok: a mask's black and white
      const colours: [string, string] = onMaskFill ? (state.brush.erase ? [hideC, showC] : [showC, hideC]) : [state.brush.colour, state.brush.background];
      const gradient: FillLook | null = line && state.fill.mode !== "colour" ? { kind: state.fill.mode, stops: fillStops(state.fill, onMaskFill ? "mask" : "layer", colours[0], colours[1]), opacity: state.fill.opacity * (onMaskFill ? 0.5 : 1), line, selection: state.selection } : null;
      drawOverlay(overlay, state.doc, view, { hover, brush }, { box, line, gradient });
      if (state.quick) {
        const [left, top] = toDevice(-state.doc.canvas.width_px / state.doc.canvas.height_px, -1);
        const [right, bottom] = toDevice(state.doc.canvas.width_px / state.doc.canvas.height_px, 1);
        const ready = !state.selection || selectionReady(state.selection);
        timings.time("quick-mask", () => quickMask.show({ selection: state.selection, ready, ack: state.lastAck, view: `${JSON.stringify(view)} ${glCanvas.width}x${glCanvas.height}`, look: state.quick!.view, toDevice, scale: view.zoom * view.dpr, frame: [left, top, right, bottom] }));
      } else quickMask.clear();
      timings.time("ants", () => paintAnts(marquee));
    };
    const offCover = onCover(() => {
      selectionMask = null; // (made without the picture)
      invalidate();
    });

    // Ask the engine for whatever is missing, but only once drags and zooms have gone quiet.
    // While a drag or a slider is held nothing is asked for: a layer being moved is drawn from the picture on
    // hand, strokes and all. Only painting on, or beside, a layer just moved or a view just changed asks for what was missing.
    const pump = () => {
      window.clearTimeout(pumpTimer);
      const state = useApp.getState();
      if (!state.doc || state.viewSize.width === 0 || (state.gestures > 0 && !(stroke && !state.training))) return;
      const wait = state.settleAt - Date.now();
      if (wait > 0) {
        pumpTimer = window.setTimeout(pump, wait + 2);
        return;
      }
      const view = currentView();
      const region = wantedRegion(state.doc, view);
      if (!region) return;
      const shown = scene(state);
      compositor.prune(shown.doc);
      if (compositor.settle(shown.doc, view, shown.renderKeys, shown.maskKeys)) invalidate();
      ledger.keep(new Set(state.doc.layers.map((l) => l.id)));
      const cached = compositor.cached();
      const { reach, maskReach, ...needed } = missing(state, view, hold ? hold.cached(cached) : cached, state);
      const request = (id: string, kind: "layer" | "mask", key: string) => {
        // a stroke the engine has not answered: the picture is asked for once its key is known. One it has: once the hand is off
        const seq = hold?.now.has(id) ? hold.ahead() : compositor.ahead(kind, id);
        if (seq !== undefined && (stroke || state.lastAck < seq)) return;
        const wanted = paddedRegion(region, (kind === "layer" ? reach : maskReach)[id] ?? 0, state.doc!);
        const req = ledger.want(`${kind}:${id}`, key, JSON.stringify(wanted));
        if (req !== null) {
          send({ type: "render", layer: id, kind, region: wanted, req });
          timings.add({ what: "request", layer: id, kind, n: wanted.width * wanted.height });
        }
      };
      needed.layers.forEach((id) => request(id, "layer", state.renderKeys[id]));
      needed.masks.forEach((id) => request(id, "mask", state.maskKeys[id]!));
    };

    /** A picture of a new layer waits for the others while a hold lasts. */
    const keptAside = (kind: "layer" | "mask", frame: Frame): boolean => {
      const { layer } = frame.header;
      if (!hold?.now.has(layer)) return false;
      const state = useApp.getState();
      hold.take(kind, frame, state.lastAck, (kind === "mask" ? state.maskKeys : state.renderKeys)[layer]);
      invalidate();
      return true;
    };
    const offLayer = onFrame("layer", (frame) => {
      if (!ledger.accepts(`layer:${frame.header.layer}`, frame.header.req, frame.header.final)) return; // superseded
      const doc = useApp.getState().doc;
      if (keptAside("layer", frame)) return;
      if (!doc || !settles("layer", frame)) return;
      if (holdFrame(frame)) return; // a text layer drawn in the page until the engine catches up
      // a rough first pass does not blur a sharp picture of the same thing that still fills the screen
      if (!frame.header.final && frame.header.region && !passServes(compositor.shown(frame.header.layer), frame.header.key ?? "", frame.header.region, doc, currentView())) return;
      timings.add({ what: "frame", layer: frame.header.layer, kind: "layer", n: frame.header.width * frame.header.height, note: frame.header.final ? "final" : "pass" });
      timings.time("upload", () => compositor.setLayerFrame(frame, doc), { layer: frame.header.layer, kind: "layer" });
      pictures += 1;
      invalidate();
    });
    const offNone = onMessage((message) => {
      if (message.type !== "render_none" || message.kind === "thumb") return;
      if (!ledger.settle(`${message.kind}:${message.layer}`, message.req) || !hold) return;
      hold.fail(message.kind, message.layer);
      invalidate();
    });
    const offMask = onFrame("mask", (frame) => {
      if (!ledger.accepts(`mask:${frame.header.layer}`, frame.header.req, frame.header.final)) return;
      const doc = useApp.getState().doc;
      if (keptAside("mask", frame)) return;
      if (!doc || !settles("mask", frame)) return;
      timings.add({ what: "frame", layer: frame.header.layer, kind: "mask", n: frame.header.width * frame.header.height, note: frame.header.final ? "final" : "pass" });
      timings.time("upload", () => compositor.setMaskFrame(frame, doc), { layer: frame.header.layer, kind: "mask" });
      pictures += 1;
      invalidate();
    });

    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      for (const canvas of [glCanvas, overlay, antsCanvas, quickRef.current!]) {
        canvas.width = Math.max(1, Math.round(rect.width * dpr));
        canvas.height = Math.max(1, Math.round(rect.height * dpr));
      }
      compositor.cleared();
      useApp.getState().setViewSize(rect.width, rect.height);
      // Setting a canvas's size clears it. Draw again now, before the browser shows the frame, or
      // dragging a divider flashes the cleared canvas.
      dirty = true;
      paint();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(wrap);
    resize();

    let spaceHeld = false; // Space held: a drag pans, whatever the tool
    let altDown = false; // Alt held: the Move tool would drag a copy
    const showToolCursor = () => {
      const { tool, eyedropper, transforming } = useApp.getState();
      wrap.style.cursor = drag?.kind === "pan" ? "grabbing" : spaceHeld ? "grab" : toolCursor(tool, !!eyedropper, !transforming && (altDown || !!drag?.copies));
    };
    // the gesture the drag under way holds (see holdGesture): released however the drag ends
    let endHold: (() => void) | null = null;
    const release = () => {
      endHold?.();
      endHold = null;
    };
    /** A copy just made shows its source's pictures, with the strokes on them, until the engine has drawn its own. */
    const dress = (doc: Doc) => {
      for (const { id } of doc.layers) {
        const source = copySource(id);
        if (!source || dressed.has(id)) continue;
        dressed.add(id);
        if (!hold?.now.has(source)) compositor.copyPictures(source, id);
        extents.copy(source, id);
      }
    };
    const unsubscribe = useApp.subscribe((state, previous) => {
      if (state.doc && state.doc !== previous.doc) {
        if (previous.doc) {
          const before = scene(previous);
          if (swapped(previous.doc, state.doc)) {
            const next = new Hold(before, state as Shown, mergeGroups);
            hold = next.now.size ? next : null; // none: undone before the pictures came
            ledger.keep(new Set(state.doc.layers.map((l) => l.id).filter((id) => !next.now.has(id)))); // a picture still to come is of the old layer
          } else hold?.follow(state.doc);
          compositor.follow(before.doc, hold ? hold.doc : state.doc);
        }
        dress(state.doc);
      }
      if ((state.lastAck !== previous.lastAck || state.renderKeys !== previous.renderKeys || state.maskKeys !== previous.maskKeys) && compositor.answer(state.lastAck, state.renderKeys, state.maskKeys, hold?.was)) pictures += 1;
      if (state.doc !== previous.doc || state.solo !== previous.solo || state.targetView !== previous.targetView) pictures += 1;
      // the transform box closing (Esc, Enter), or the dragged layers going, ends the drag
      if (movesLayers(drag) && ((drag.box && !state.transforming) || (state.doc !== previous.doc && !drag.held.layers.some((s) => state.doc?.layers.some((l) => l.id === s.id))))) endDrag();
      // an undo or redo in the middle of a marquee drag ends the drag: it would build on the selection undone
      if (draft?.tool === "marquee" && state.selection !== previous.selection) {
        draft = null;
        drag = null; // the rest of the drag does nothing
        release();
        invalidate();
      }
      if (state.tool !== previous.tool || state.brush !== previous.brush || state.maskView !== previous.maskView || state.maskOverlay !== previous.maskOverlay || state.selectedId !== previous.selectedId || state.solo !== previous.solo || state.transforming !== previous.transforming || state.eyedropper !== previous.eyedropper) {
        if (quickStroke && (!state.quick || state.tool !== previous.tool)) {
          // left in the middle of a stroke (Esc, another tool): it is dropped
          quickStroke = null;
          quickMask.cancel();
          drag = null;
          release();
        }
        showToolCursor();
        invalidate();
      }
      if (state.doc && state.needsFit && state.viewSize.width > 0) {
        state.setViewport(fitView(state.doc, state.viewSize.width, state.viewSize.height));
        return;
      }
      if (state.connected && !previous.connected) ledger.clear(); // nothing asked before the drop will be answered
      // Esc while dragging the eyedropper: the drag ends and the colour goes back
      if (previous.eyedropper && !state.eyedropper && drag?.kind === "pick" && picking === previous.eyedropper) {
        const p = picking;
        picking = null;
        drag = null;
        endPick();
        p.cancel?.();
        release();
      }
      if (state.theme !== previous.theme) {
        requestAnimationFrame(() => {
          chrome = { well: cssColour("--c-well"), checkA: cssColour("--c-check-a"), checkB: cssColour("--c-check-b") };
          antsInk = { dark: cssColour("--c-well"), light: cssColour("--c-ink") };
          invalidate();
        });
      }
      invalidate();
      pump();
    });

    // ---------------------------------------------------------------- tools
    const toDoc = (event: { clientX: number; clientY: number }): [number, number] => {
      const rect = wrap.getBoundingClientRect();
      const { viewport } = useApp.getState();
      return [viewport.cx + (event.clientX - rect.left - rect.width / 2) / viewport.zoom, viewport.cy + (event.clientY - rect.top - rect.height / 2) / viewport.zoom];
    };

    let shiftHeld = false;
    let altHeld = false;
    let picking: Eyedropper | null = null;
    // Reading colours: a copy of what the canvas shows is made at the press and its pixels read from
    // then on. It is made again when the view leaves it, and, following live, when the view or picture changes.
    let reading: { live: boolean; without?: Eyedropper["without"]; doc: Doc | null; copy: ReturnType<Compositor["copyShown"]> | null; view: View; of: string } | null = null;
    let pictures = 0; // counts the changes to what the canvas draws from
    const reader: CanvasReader = {
      begin: (live, without) => {
        reader.end();
        reading = { live, without, doc: scene(useApp.getState()).doc, copy: null, view: currentView(), of: "" };
      },
      read: (clientX, clientY) => {
        const state = useApp.getState();
        if (!reading || !state.doc) return null;
        const { canvas: page } = state.doc;
        const [x, y] = toDoc({ clientX, clientY });
        if (Math.abs(x) >= page.width_px / page.height_px || Math.abs(y) >= 1) return null; // beside the document
        const view = currentView();
        /** The point's pixel in a copy made for view `v`. */
        const at = (v: View): [number, number] => [((x - v.cx) * v.zoom + v.width / 2) * v.dpr, ((y - v.cy) * v.zoom + v.height / 2) * v.dpr];
        if (!withinView(at(view), view)) return null; // over a panel: the document goes on under it, unseen
        // pictures drawn since the press may hold the colour being picked (letters, a palette): the copy
        // from the press goes on serving wherever it reaches
        const reaches = () => withinView(at(reading!.view), reading!.view);
        const of = JSON.stringify([view, glCanvas.width, glCanvas.height, reading.live && pictures]);
        if (!reading.copy || (reading.of !== of && (reading.live || reading.without || !reaches()))) {
          reading.copy?.free();
          const now = scene(state);
          const doc = (reading.live ? now.doc : reading.doc) ?? now.doc;
          // an effect's eyedropper reads its layer as the effect receives it; any other reads what is on screen
          const shown = reading.without ? beforeEffect(doc, reading.without) : compositor.maskOnly ? doc : shownOf({ ...now, doc }, state);
          reading.copy = compositor.copyShown(shown, view, !!reading.without);
          reading.of = of;
          reading.view = { ...view, dpr: glCanvas.width / view.width };
        }
        const px = reading.copy.at(...at(reading.view));
        return overBackground(px, page.background && !reading.without && !compositor.maskOnly ? parseHex(page.background) : null);
      },
      end: () => {
        reading?.copy?.free();
        reading = null;
      },
    };
    setCanvasReader(reader);
    /** One read of a pick on the canvas: a colour goes to `p`, and the chip by the pointer shows it. */
    let pickAt: { x: number; y: number } | null = null;
    let pickFrame = 0;
    let picked: string | null = null;
    const readPick = (p: Eyedropper, done: boolean) => {
      cancelAnimationFrame(pickFrame);
      pickFrame = 0;
      if (!pickAt) return;
      const hex = reader.read(pickAt.x, pickAt.y);
      if (hex) picked = hex;
      if (picked && (hex || done)) p.pick(picked, done);
      showLoupe({ ...pickAt, hex: picked, read: !!hex });
    };
    const endPick = () => {
      cancelAnimationFrame(pickFrame);
      pickFrame = 0;
      pickAt = picked = null;
      reader.end();
      showLoupe(null);
    };
    /** The topmost shown layer with pixels under the pointer, read off each layer's own composite. */
    const layerUnderPointer = (event: PointerEvent): string | null => {
      const state = useApp.getState();
      const shown = shownOf(scene(state), state);
      const [x, y] = toDoc(event);
      // right under the pointer, and the most alpha within PICK_REACH screen pixels of it
      const around = (px: number) => {
        const h = (px + 0.5) / state.viewport.zoom;
        return { x0: x - h, y0: y - h, x1: x + h, y1: y + h, width: 2 * px + 1, height: 2 * px + 1 };
      };
      const maxAlpha = (rgba: Uint8Array) => {
        let most = 0;
        for (let i = 3; i < rgba.length; i += 4) most = Math.max(most, rgba[i]);
        return most / 255;
      };
      const found = layerUnder(shown, {
        at: (one) => compositor.readComposite(one, around(0))[3] / 255,
        near: (one) => maxAlpha(compositor.readComposite(one, around(PICK_REACH))),
        inBox: (layer) => {
          if (layer.kind !== "text") return null;
          const box = textBox(layer, invalidate);
          return box && insideBox(box, x, y);
        },
      });
      invalidate(); // reading back rebuilt the screen's targets
      // a layer drawn in place of a merge's result is the result
      return found && !state.doc!.layers.some((l) => l.id === found) ? ([...(hold?.now ?? [])].at(-1) ?? null) : found;
    };
    // the last stroke's end, so Shift-click can draw straight on from it
    const QUICK = "quick-mask"; // the id its last dab goes under
    let lastDab: { id: string; at: [number, number]; above?: string } | null = null;
    type Drag = { kind: "pan" | "move" | "rotate" | "scale" | "brush" | "marquee" | "fill" | "pick"; startX: number; startY: number; start: any; gesture: string; id?: string; on?: "mask" | "layer"; middle?: boolean; moved?: boolean } & Partial<Moving>;
    /** A drag that moves, turns or scales the selected layers: where each began, where the pointer
     * pressed and now is, and the selections to go back to. `copying`: a copy is made once it moves. */
    type Moving = { held: Held; box?: Box; handle?: number; pressed: Pointer; at: Pointer; copying: boolean; copies?: Copy[]; selected: string[]; selection: Selection | null };
    type Pointer = { clientX: number; clientY: number };
    let drag: Drag | null = null;
    const movesLayers = (d: Drag | null): d is Drag & Moving => !!d?.held;
    const endDrag = () => {
      drag = null;
      release();
      showToolCursor();
    };
    /** Put the dragged layers where the pointer has them, with Shift and Alt as they are now. */
    const dragLayers = (shift: boolean, alt: boolean) => {
      if (!movesLayers(drag)) return;
      if (drag.copying) {
        if (Math.hypot(drag.at.clientX - drag.pressed.clientX, drag.at.clientY - drag.pressed.clientY) < COPY_AFTER) return;
        // what was pressed is copied, whatever is selected by now; the copies are dragged from here on
        const main = groupsAround(useApp.getState().doc!.layers, drag.id!).find((g) => drag!.held!.ids.includes(g)) ?? drag.id;
        const copies = copyLayers([...drag.held.ids].sort((a, b) => Number(a === main) - Number(b === main)), drag.gesture);
        drag.held = takeHold(useApp.getState().doc!, copies.map((c) => c.copy)); // they lie where what they were made from does
        drag.copies = copies;
        drag.copying = false;
        showToolCursor();
      }
      const [x, y] = toDoc(drag.at);
      const t = drag.start;
      let how: GroupMove;
      if (drag.kind === "move") {
        let [dx, dy] = [x - drag.startX, y - drag.startY];
        if (shift) [dx, dy] = lockMove(dx, dy);
        how = { kind: "move", dx, dy };
      } else if (drag.kind === "rotate") {
        // the transform box turns about its centre
        const pivot: [number, number] = drag.box ? drag.box.centre : [t.tx, t.ty];
        how = { kind: "rotate", pivot, angle: turnTo(pivot, [drag.startX, drag.startY], [x, y], t.rotation, shift) - t.rotation };
      } else if (drag.box && drag.handle !== undefined) {
        // a handle of the transform box: a side stretches its axis, a corner both (Shift keeps the
        // proportions); the opposite handle stays put, or the centre with Alt
        const { pivot: about, fx, fy } = stretchAt(drag.box, drag.handle, x, y, t.rotation, shift, alt);
        how = { kind: "stretch", pivot: about, rotation: t.rotation, fx, fy };
      } else return;
      drag.moved = true;
      const { gesture } = drag;
      for (const cmd of placeHeld(drag.held, how)) useApp.getState().sendCmd(cmd, gesture);
    };
    /** Esc or undo in the middle of a Move drag: the layers go back, a copy goes, and no undo step is left. */
    const cancelMove = () => {
      if (!movesLayers(drag)) return;
      const { held, copies, gesture, moved, selected, selection } = drag;
      endDrag();
      if (!moved) return;
      if (copies) dropCopies(copies, gesture, selected);
      else for (const cmd of putBack(held)) useApp.getState().sendCmd(cmd, gesture);
      // a marquee selection went along: exactly where it was, so the engine sees nothing changed
      if (useApp.getState().selection !== selection) useApp.getState().sendCmd({ op: "set_selection", selection, label: "Move selection" }, gesture);
    };
    showToolCursor();

    // (a press that waited for the selection may be over by the time it is taken)
    const capture = (event: PointerEvent) => {
      try {
        wrap.setPointerCapture(event.pointerId);
      } catch {
        // nothing to capture
      }
    };
    const uncapture = (event: PointerEvent) => {
      if (wrap.hasPointerCapture(event.pointerId)) wrap.releasePointerCapture(event.pointerId);
    };
    let button = 1; // the button the drag began with, as in PointerEvent.buttons
    const onPointerDown = (event: PointerEvent) => {
      button = event.button === 1 ? 4 : event.button === 2 ? 2 : 1;
      let state = useApp.getState();
      if (!state.doc) return;
      // the type overlay handles its own pointer: React's stopPropagation comes too late for this listener
      if (typeOwns(event.target) && event.button !== 1 && !spaceHeld) return;
      const panning = state.tool === "hand" || event.button === 1 || spaceHeld;
      if (event.button !== 0 && !panning) return;
      // the Move tool selects the layer under the pointer (Shift adds it), then drags it
      if (state.tool === "move" && !state.transforming && !panning) {
        const under = layerUnderPointer(event);
        const pick = clickPick(state.selectedIds, under, event.shiftKey && !event.altKey, under ? groupsAround(state.doc.layers, under) : []); // Alt copies what is pressed: Shift then only locks
        if (pick) state.select(pick.id, pick.mode);
        state = useApp.getState();
      }
      const layer = selectedLayer(state);
      capture(event);
      event.preventDefault();
      // the eyedropper: asked for, the tool, or Alt with the brush or fill picks the brush colour
      const byTool = state.tool === "eyedropper" && !state.eyedropper && !panning ? paintDropper(event.altKey ? "background" : "colour") : null;
      const dropper = state.eyedropper ?? byTool ?? (event.altKey && !state.quick && (state.tool === "brush" || state.tool === "fill") ? { pick: (colour: string) => useApp.getState().setBrush({ colour }) } : null);
      if (dropper && !panning) {
        picking = dropper;
        drag = { kind: "pick", startX: 0, startY: 0, start: null, gesture: "" };
        if (byTool) state.setEyedropper(byTool); // Esc and another tool put it away as one asked for: the colour goes back
        reader.begin(!dropper.without, dropper.without);
        pickAt = { x: event.clientX, y: event.clientY };
        readPick(dropper, false);
        release();
        if (dropper.without) endHold = state.holdGesture(); // a paint colour changes no picture: training goes on showing
        return;
      }
      if (state.quick && !panning) {
        const at = toDoc(event);
        if (state.tool === "fill") {
          // all of the mask at once
          if (!quickErases(state)) selectAll();
          else if (state.selection) state.setSelection(null, "Deselect");
          return;
        }
        if (state.tool === "marquee") {
          const mode = event.shiftKey ? "add" : event.altKey || quickErases(state) ? "subtract" : "add";
          draft = { tool: "marquee", from: at, to: at, base: state.selection, mode };
          drag = { kind: "marquee", startX: at[0], startY: at[1], start: null, gesture: "" };
        } else {
          const { brush } = state;
          const from = event.shiftKey && lastDab?.id === QUICK ? lastDab.at : at;
          const stroke: QuickStroke = { brush, erase: quickErases(state), seed: Math.floor(Math.random() * 2 ** 31), points: [from] };
          const { zoom, dpr } = currentView();
          const stamper = new Stamper(glCanvas.width, glCanvas.height, Math.max(0.5, (brush.size / 2) * zoom * dpr), brush, brush.flow, stroke.seed, toDevice(...from));
          if (from !== at) {
            stroke.points.push(at);
            stamper.lineTo(...toDevice(...at));
          }
          quickStroke = { stroke, stamper, last: at };
          quickMask.begin(stroke, stamper);
          drag = { kind: "brush", startX: at[0], startY: at[1], start: null, gesture: "" };
          invalidate();
        }
        release();
        endHold = state.holdGesture();
        return;
      }
      const taken = state.tool === "move" || state.transforming ? state.selectedIds : marks(state.tool) ? [layer?.id] : [];
      if (!panning && heldByMerge(taken)) return;
      // pixels asked of a live layer go on a new pixel layer above it, added in the stroke's undo step
      let target = layer;
      let paintGesture: string | undefined;
      const madeAbove = lastDab?.above === layer?.id ? state.doc?.layers.find((l) => l.id === lastDab!.id) : undefined;
      if (layer && !panning && event.shiftKey && paints(state.tool) && madeAbove && strokeWhere(layer, state.brush.on, state.tool as "brush" | "eraser" | "fill") === "above") {
        target = madeAbove; // Shift-click on the live layer again: the line goes on the pixel layer the last stroke made
      } else if (layer && !panning && marks(state.tool) && strokeWhere(layer, state.brush.on, state.tool as "brush" | "eraser" | "fill") === "above") {
        const id = `pixels-${newGestureId()}`;
        paintGesture = newGestureId();
        state.sendCmd({ op: "add_pixels", above: layer.id, id }, paintGesture); // its reply selects it
        // the new layer is in the document at once (see applyLocal), so the stroke shows on it from the first dab
        target = useApp.getState().doc?.layers.find((l) => l.id === id) ?? ({ ...layer, id, name: "Pixels", kind: "pixels", mask: null } as unknown as Layer);
      }
      if (panning || !layer || !target) {
        drag = { kind: "pan", startX: event.clientX, startY: event.clientY, start: { ...state.viewport }, gesture: "", middle: event.button === 1, moved: false };
        showToolCursor();
      } else if (state.tool === "marquee") {
        const at = toDoc(event);
        const base = state.selection;
        draft = { tool: "marquee", from: at, to: at, base, mode: dragMode(base, at, event.shiftKey, event.altKey, state.marqueeOp) };
        drag = { kind: "marquee", startX: at[0], startY: at[1], start: null, gesture: "" };
      } else if (marks(state.tool) && brushTarget(target, state.brush.on) === "locked") {
        // the eraser on a live layer: it has no pixels to erase until it is rasterized
        state.notify(isGroup(layer) ? `${layer.name} is a group: select a layer in it to erase, or erase its mask.` : `${layer.name} is a live layer: Rasterize it to erase its pixels, or erase its mask.`, "info");
        return;
      } else if (state.tool === "fill") {
        const at = toDoc(event);
        draft = { tool: "fill", from: at, to: at };
        drag = { kind: "fill", startX: at[0], startY: at[1], start: null, gesture: paintGesture ?? "", id: target.id, on: brushTarget(target, state.brush.on) === "layer" ? "layer" : "mask" };
      } else if (paints(state.tool)) {
        const [x, y] = toDoc(event);
        strokeDown = performance.now();
        timings.add({ what: "input", note: "stroke-down" });
        const on = brushTarget(target, state.brush.on) === "layer" ? "layer" : "mask";
        if (on === "layer") compositor.prepare(hold?.standIn(target.id) ?? target.id, scene(state).doc, currentView());
        drag = { kind: "brush", startX: x, startY: y, start: null, gesture: "", id: target.id };
        // from here the stroke is stamped into the picture as it grows, dab for dab as the engine will on release
        const view = currentView();
        strokeCanvas.width = glCanvas.width;
        strokeCanvas.height = glCanvas.height;
        const ctx = strokeCanvas.getContext("2d")!;
        ctx.globalCompositeOperation = "source-over";
        ctx.fillStyle = "black";
        ctx.fillRect(0, 0, strokeCanvas.width, strokeCanvas.height);
        const brush = state.brush;
        const seed = Math.floor(Math.random() * 2 ** 31);
        // Shift-click draws a straight line on from where the last stroke on this layer ended
        const here: [number, number] = [x, y];
        const from = event.shiftKey && lastDab?.id === target.id ? lastDab.at : here;
        const stamper = new Stamper(strokeCanvas.width, strokeCanvas.height, Math.max(0.5, (brush.size / 2) * view.zoom * view.dpr), brush, brush.flow, seed, toDevice(from[0], from[1]));
        stroke = { brush, tool: state.tool, on, id: target.id, above: target.id !== layer.id ? layer.id : undefined, gesture: paintGesture, seed, points: [from], last: here, stamper, selection: state.selection };
        if (from !== here) {
          stroke.points.push(here);
          stamper.lineTo(...toDevice(x, y));
        }
        const erase = strokeCommand(brush, state.tool, on, target.id, [], seed).erase;
        const hex = brush.colour.replace("#", "");
        compositor.stroke = {
          layer: hold?.standIn(target.id) ?? target.id,
          mode: on === "mask" ? 1 : erase ? 3 : 2,
          opacity: brush.opacity,
          value: erase ? 0 : 1,
          colour: [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255) as [number, number, number],
          canvas: strokeCanvas,
          dirty: true,
        };
        showFresh();
      } else {
        const [x, y] = toDoc(event);
        // every selected layer goes along
        const at = { clientX: event.clientX, clientY: event.clientY };
        state.keepSelection(); // the press takes hold of what is selected
        const moving: Moving = { held: takeHold(state.doc!, state.selectedIds), pressed: at, at, copying: false, selected: state.selectedIds, selection: state.selection };
        if (state.transforming) {
          // the box decides: a handle scales, the inside moves, the outside turns; Esc takes all of it back
          const box = boxFor(layer, state.doc!.canvas.width_px / state.doc!.canvas.height_px, invalidate);
          const grab = grabAt(box, x, y, 10 / state.viewport.zoom);
          drag = { kind: grab.kind, startX: x, startY: y, start: { ...layer.transform }, gesture: state.transformEdit?.gesture ?? newGestureId(), id: layer.id, ...moving, box, handle: grab.kind === "scale" ? grab.handle : undefined };
        } else if (state.tool === "move") {
          drag = { kind: "move", startX: x, startY: y, start: { ...layer.transform }, gesture: newGestureId(), id: layer.id, ...moving, copying: event.altKey };
        } else return;
      }
      release();
      endHold = state.holdGesture();
    };

    const onPointerMove = (event: PointerEvent) => {
      // letting go of the drag's button while another is held comes as a move, not as pointerup
      if (drag && !(event.buttons & button)) return onPointerUp(event);
      const state = useApp.getState();
      if (paints(state.tool)) {
        hover = toDoc(event);
        invalidate();
      }
      if (!drag && state.tool === "marquee" && !spaceHeld && !state.quick) {
        // a press inside the selection moves it
        wrap.style.cursor = dragMode(state.selection, toDoc(event), event.shiftKey, event.altKey, state.marqueeOp) === "move" ? "move" : toolCursor("marquee", false);
      }
      if (!drag && state.transforming && !paints(state.tool) && !spaceHeld) {
        // show what a press here would do
        const layer = selectedLayer(state);
        if (layer && state.doc) {
          const box = boxFor(layer, state.doc.canvas.width_px / state.doc.canvas.height_px, invalidate);
          const [x, y] = toDoc(event);
          wrap.style.cursor = cursorFor(grabAt(box, x, y, 10 / state.viewport.zoom), box);
        }
      }
      if (!drag) {
        if (altDown !== event.altKey) {
          altDown = event.altKey; // pressed or let go while another window had the keys
          if (state.tool === "move" && !state.transforming) showToolCursor();
        }
        return;
      }
      if (movesLayers(drag)) {
        drag.at = { clientX: event.clientX, clientY: event.clientY };
        dragLayers(event.shiftKey, event.altKey);
        return;
      }
      if (drag.kind === "pick") {
        pickAt = { x: event.clientX, y: event.clientY };
        if (!pickFrame) pickFrame = requestAnimationFrame(() => picking && readPick(picking, false)); // one read a frame
        return;
      }
      if (draft && (drag.kind === "marquee" || drag.kind === "fill")) {
        draft.to = drag.kind === "fill" && event.shiftKey ? snapAngle(draft.from, toDoc(event)) : toDoc(event);
        [shiftHeld, altHeld] = [event.shiftKey, event.altKey];
        invalidate();
        return;
      }
      if (quickStroke) {
        const { stroke: s, stamper } = quickStroke;
        const at = (quickStroke.last = toDoc(event));
        const last = s.points[s.points.length - 1];
        if (Math.hypot(at[0] - last[0], at[1] - last[1]) >= s.brush.size / 16) {
          s.points.push(at);
          timings.time("input", () => {
            stamper.lineTo(...toDevice(...at));
            quickMask.stamped();
          }, { note: "quick-stroke" });
          invalidate();
        }
        return;
      }
      if (drag.kind === "brush") {
        if (!stroke) return;
        stroke.last = hover!;
        const last = stroke.points[stroke.points.length - 1];
        if (Math.hypot(hover![0] - last[0], hover![1] - last[1]) >= stroke.brush.size / 16) {
          // the preview stamps along exactly the points the engine will get
          stroke.points.push(hover!);
          const s = stroke;
          timings.time("input", () => {
            s.stamper.lineTo(...toDevice(hover![0], hover![1]));
            showFresh();
          }, { note: "stroke-move" });
        }
        return;
      }
      if (drag.kind === "pan") {
        if (Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > 3) drag.moved = true;
        const v = drag.start;
        state.setViewport({ zoom: v.zoom, cx: v.cx - (event.clientX - drag.startX) / v.zoom, cy: v.cy - (event.clientY - drag.startY) / v.zoom });
      }
    };

    const onPointerUp = (event: PointerEvent) => {
      if (!drag) return;
      if (drag.kind === "pick") {
        const p = picking;
        picking = null; // cleared first: the eyedropper going away below is not an Esc
        drag = null;
        pickAt = { x: event.clientX, y: event.clientY };
        if (p) readPick(p, true);
        endPick();
        if (p && useApp.getState().eyedropper === p) useApp.getState().setEyedropper(null);
        uncapture(event);
        release();
        return;
      }
      if (quickStroke) {
        const { stroke: s, stamper, last } = quickStroke;
        quickStroke = null;
        if (s.points[s.points.length - 1] !== last) {
          s.points.push(last);
          stamper.lineTo(...toDevice(...last));
        }
        stamper.finish();
        lastDab = { id: QUICK, at: last };
        const { id: _id, colour: _colour, ...cmd } = strokeCommand(s.brush, "brush", "layer", "", s.points, s.seed);
        // (finished on the canvas first: sending it brings on a new look at the state)
        quickMask.finish(useApp.getState().lastSeq + 1);
        useApp.getState().sendCmd({ ...cmd, on: "selection", erase: s.erase } as Command);
        invalidate();
      }
      if (drag.kind === "brush" && stroke) {
        const s = stroke;
        if (s.points[s.points.length - 1] !== s.last) {
          s.points.push(s.last);
          s.stamper.lineTo(...toDevice(s.last[0], s.last[1]));
        }
        lastDab = { id: s.id, at: s.last, above: s.above };
        if (s.tool === "brush" && s.on === "layer") rememberColours(s.brush.colour);
        s.stamper.finish();
        showFresh();
        useApp.getState().sendCmd({ ...strokeCommand(s.brush, s.tool, s.on, s.id, s.points, s.seed), ...(s.selection ? { selection: s.selection } : {}) } as Command, s.gesture);
        // the stroke goes on the layer's picture, and stays there until the engine's version arrives
        const { box } = s.stamper;
        const live = compositor.stroke;
        if (live && box.x1 > box.x0 && box.y1 > box.y0) {
          timings.add({ what: "stroke-sent", layer: s.id });
          if (live.mode === 2) inked(s.id, s.points, (s.brush.size / 2) * (1 + 2 * s.brush.scatter));
          const view = currentView();
          const seen = { cx: view.cx, cy: view.cy, halfX: view.width / 2 / view.zoom, halfY: view.height / 2 / view.zoom };
          mark(s.on === "mask" ? "mask" : "layer", s.id, () => ({ mode: live.mode, opacity: live.opacity, value: live.value, colour: live.colour, cover: live.canvas, window: seen }));
        }
        stroke = null;
        compositor.stroke = null;
        invalidate();
      }
      if (draft) {
        const state = useApp.getState();
        const to = draft.tool === "fill" && event.shiftKey ? snapAngle(draft.from, toDoc(event)) : toDoc(event);
        if (draft.tool === "marquee") {
          // a click with no drag deselects; the draft goes first, so this selection reads as the drag's own, not an undo during it
          const m = draft;
          draft = null;
          const made = marqueeResult(m.mode ?? "new", m.base ?? null, m.from, to, state.marqueeShape, event.shiftKey, event.altKey);
          state.setSelection(made, marqueeLabel(m.mode ?? "new", made));
        } else if (drag.id && drag.on) {
          const layer = { id: drag.id };
          {
            const on = drag.on;
            const [hide, show] = ["#000000", "#ffffff"]; // theme-ok: a mask's black and white
            const [first, second] = on === "mask" ? (state.brush.erase ? [hide, show] : [show, hide]) : [state.brush.colour, state.brush.background];
            const cmd = fillCommand(layer.id, on, state.fill, first, second, draft.from, to, state.selection);
            state.sendCmd(cmd as Command, drag.gesture || undefined);
            const flat = !("gradient" in cmd); // a click, or a drag as short as one
            const stops: [number, string][] = flat ? [[0, first], [1, first]] : fillStops(state.fill, on, first, second);
            if (on === "layer") {
              rememberColours(...(flat ? [first] : stops.map(([, c]) => c)));
              const [x, y] = [state.doc!.canvas.width_px / state.doc!.canvas.height_px, 1];
              const [x0, y0, x1, y1] = (state.selection && selectionBounds(state.selection)) ?? [-x, -y, x, y];
              inked(layer.id, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], 0);
            }
            const look = { kind: flat ? ("linear" as const) : (state.fill.mode as "linear" | "radial"), stops, opacity: state.fill.opacity, line: [draft.from, flat ? [draft.from[0] + 1, draft.from[1]] : to] as FillLook["line"] };
            mark(on, layer.id, (region) => areaMark(region, state.selection, on === "mask" ? 1 : 2, look));
          }
        }
        draft = null;
        invalidate();
      }
      if (drag.kind === "pan" && drag.middle && !drag.moved) useApp.getState().requestFit(); // a middle click, not a drag
      altDown = event.altKey;
      uncapture(event);
      const [moved, panned] = [movesLayers(drag), drag.kind === "pan"];
      drag = null;
      release();
      if (panned || (moved && !useApp.getState().transforming)) showToolCursor();
    };

    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      if (holding()) return whenSelected(() => onWheel(event)); // a press that waits is to land where it was made
      const state = useApp.getState();
      const [x, y] = toDoc(event);
      const factor = Math.exp(-event.deltaY * (event.ctrlKey ? 0.01 : 0.0015));
      const zoom = Math.min(2e5, Math.max(5, state.viewport.zoom * factor));
      const k = state.viewport.zoom / zoom;
      // keep the document point under the cursor where it is
      state.setViewport({ zoom, cx: x - (x - state.viewport.cx) * k, cy: y - (y - state.viewport.cy) * k });
    };

    const holdSpace = (held: boolean) => {
      if (held === spaceHeld) return; // a held key repeats
      spaceHeld = space.held = held;
      if (!drag) showToolCursor();
    };
    const onKey = (event: KeyboardEvent) => {
      const focused = describeTarget(event.target);
      if (event.code !== "Space" || (focused && isTextEntry(focused))) return;
      event.preventDefault(); // otherwise releasing Space clicks whichever button was used last
      holdSpace(event.type === "keydown");
    };
    // A number field keeps its keys to itself. Space is none of them while the pointer is over the canvas:
    // the field is left (its value is committed) and Space goes on to pan.
    const onFieldSpace = (event: KeyboardEvent) => {
      const focused = describeTarget(event.target);
      if (event.code !== "Space" || !focused || !noSpaces(focused) || !wrap.matches(":hover")) return;
      (event.target as HTMLElement).blur();
      event.preventDefault();
      holdSpace(true);
    };
    // Before the shortcuts get a key: what it does to layers being dragged.
    const onDragKey = (event: KeyboardEvent) => {
      const down = event.type === "keydown";
      if (event.key === "Alt" && altDown !== down) {
        altDown = down;
        const state = useApp.getState();
        if (state.tool === "move" && !state.transforming) showToolCursor();
      }
      // X and D would move the paint colours from under the pick, which on Esc puts back only its own
      if (drag?.kind === "pick" && down && changesColours(event)) event.stopImmediatePropagation();
      if (!movesLayers(drag)) return;
      const stop = () => {
        event.preventDefault();
        event.stopImmediatePropagation();
      };
      if (event.key === "Shift" || event.key === "Alt") {
        if (event.key === "Alt") event.preventDefault(); // the browser's menu would take the keys
        if (drag.moved && !event.repeat) dragLayers(event.shiftKey, event.altKey); // at once, not at the next move
        return;
      }
      if (!down) return;
      if (["Control", "Meta", "CapsLock"].includes(event.key)) return;
      const undo = (event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === "z";
      if (!drag.box && (event.key === "Escape" || (undo && drag.moved))) {
        cancelMove(); // this drag is what undo takes back
        stop();
      } else if (undo) endDrag(); // then the undo itself (in the transform box, back to where it began)
      else if (event.key !== "Escape") stop(); // every other key waits for the drag to end
    };
    const onBlur = () => {
      spaceHeld = space.held = false;
      altDown = false;
      if (!drag) showToolCursor();
    };

    // a press that goes by the selection waits for one still on its way (and the rest of its drag with it: input/gate.ts)
    const down = (event: PointerEvent) => {
      const state = useApp.getState();
      const paintsQuick = !!state.quick && paints(state.tool);
      const bySelection = event.button === 0 && !spaceHeld && (state.tool === "marquee" || state.tool === "move" || marks(state.tool)) && !paintsQuick;
      if (drag || !bySelection || !selectionPending(state)) return onPointerDown(event);
      event.preventDefault();
      holdEvent(event);
    };
    wrap.addEventListener("pointerdown", down);
    wrap.addEventListener("pointermove", onPointerMove);
    wrap.addEventListener("pointerup", onPointerUp);
    wrap.addEventListener("pointercancel", onPointerUp);
    const onLeave = () => {
      hover = null;
      invalidate();
    };
    wrap.addEventListener("pointerleave", onLeave);
    wrap.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("keydown", onDragKey, true);
    window.addEventListener("keyup", onDragKey, true);
    window.addEventListener("keydown", onFieldSpace, true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    window.addEventListener("blur", onBlur);

    // Delete in a selection: the pixels go (or that part of the mask is hidden) at once, like an eraser stroke.
    const offClearing = onClearing((id, on, selection) => {
      const state = useApp.getState();
      const layer = state.doc?.layers.find((l) => l.id === id);
      if (!layer || stroke) return;
      const kind = clearedOn(layer, on);
      mark(kind, id, (region) => areaMark(region, selection, kind === "layer" ? 3 : 1));
    });

    // For checking the WebGL composite against the engine's (parity checks).
    (window as any).__cppn = {
      compositor,
      readComposite: (region: Region) => compositor.readComposite(shownOf(scene(useApp.getState()), useApp.getState()), region), // what the canvas shows
      requestedCount: () => ledger.sent,
      /** Whether pictures are still to come, for the document or the view as they now are. */
      waiting: () => {
        const state = useApp.getState();
        if (!state.doc || hold || state.lastAck !== state.lastSeq) return true;
        const { layers, masks } = missing(state, currentView(), compositor.cached(), state as Shown);
        return layers.length + masks.length > 0;
      },
      quickMask,
      store: useApp,
    };

    invalidate();
    pump();
    return () => {
      endPick();
      setCanvasReader(null);
      offLayer();
      offMask();
      unsubscribe();
      observer.disconnect();
      window.clearTimeout(pumpTimer);
      cancelAnimationFrame(frameHandle);
      stopMarch();
      wrap.removeEventListener("pointerdown", down);
      wrap.removeEventListener("pointermove", onPointerMove);
      wrap.removeEventListener("pointerup", onPointerUp);
      wrap.removeEventListener("pointercancel", onPointerUp);
      wrap.removeEventListener("pointerleave", onLeave);
      wrap.removeEventListener("wheel", onWheel);
      window.removeEventListener("keydown", onDragKey, true);
      window.removeEventListener("keyup", onDragKey, true);
      window.removeEventListener("keydown", onFieldSpace, true);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
      window.removeEventListener("blur", onBlur);
      offNone();
      offPreview();
      offClearing();
      offCover();
      release();
    };
  }, []);

  const tool = useApp((s) => s.tool);
  return (
    <div ref={wrapRef} className="canvas-view" data-tool={tool}>
      <canvas ref={glRef} className="canvas-gl" />
      <canvas ref={quickRef} className="canvas-overlay" />
      <canvas ref={overlayRef} className="canvas-overlay" />
      <canvas ref={antsRef} className="canvas-overlay" />
      <TextOverlay />
      <CanvasBox />
      <LoupeChip />
    </div>
  );
}
