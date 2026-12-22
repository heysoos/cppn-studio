// While a text layer is typed into or its settings change, the canvas shows it drawn here, in the
// page, at once. The engine's picture takes over when it has caught up: until then its frames
// for that layer are kept back (the last one is kept, and shown as soon as it is current).
// A setting only tried (a font hovered in the menu) is drawn here alone: the engine never sees it,
// and when the try ends the engine's picture is put back.
import type { Doc, Frame, Layer, TextLayer, TextProps } from "../protocol";
import type { Compositor } from "../gl/compositor";
import { localAffine } from "../gl/affine";
import { wantedRegion, type View } from "../render/scheduler";
import { useApp } from "../state/store";
import { drawText } from "./draw";
import { faceFailed, fontState, loadFontList, metricsOf, readyFace, resolveFace } from "./fonts";
import { textToRegion, unitOf } from "./geometry";
import { layoutText } from "./layout";
import { isText } from "./model";

type Sink = { compositor: Compositor; invalidate: () => void; view: () => View };
let sink: Sink | null = null;
/** Layers drawn here until the engine catches up: the edit (its seq) the engine must have answered. */
const waiting = new Map<string, number>();
/** The engine's latest frame of each such layer, kept back. */
const held = new Map<string, Frame>();
let editingId: string | null = null;
/** Settings tried on a layer for a moment, drawn here only. */
const trying = new Map<string, Partial<TextProps>>();
/** The engine's frame each text layer showed last, to put back when a try ends. */
const shown = new Map<string, Frame>();
let serial = 0;
let frameHandle = 0;
let lastDrawn = new Map<string, string>();
/** Layers in a face the page cannot draw: the engine's frames show them, nothing is kept back. */
const undrawable = new Set<string>();

/** The canvas registers its compositor here. */
export function attachPreview(next: Sink): () => void {
  sink = next;
  const off = useApp.subscribe((state, previous) => {
    // type changed with the layer's placement (a scale baked into the size, its undo and redo): the
    // engine's picture of the old type would show under the new placement until its new one is
    // here, so the page draws it now, before the canvas draws again
    const changed = state.doc !== previous.doc ? typeChanged(previous.doc, state.doc) : [];
    for (const id of changed) waiting.set(id, Math.max(waiting.get(id) ?? 0, state.lastSeq));
    if (changed.length) drawNow();
    else if (state.doc !== previous.doc || state.viewport !== previous.viewport || state.viewSize !== previous.viewSize) schedule();
    if (state.lastAck !== previous.lastAck || state.renderKeys !== previous.renderKeys) release();
  });
  return () => {
    off();
    sink = null;
    held.clear();
    waiting.clear();
    trying.clear();
    undrawable.clear();
    shown.clear();
  };
}

/** What of a layer the engine's picture of it does not follow by itself. */
const PLACED: (keyof TextLayer)[] = ["transform", "name", "named", "visible", "opacity", "blend", "mask", "target", "clip", "effects", "effects_on" as keyof TextLayer];
const typeOf = (layer: TextLayer) => JSON.stringify({ ...layer, ...Object.fromEntries(PLACED.map((k) => [k, null])) });

/** The text layers in both documents whose type (words, size, box, look) differs. */
export function typeChanged(before: Doc | null, after: Doc | null): string[] {
  if (!before || !after) return [];
  const old = new Map<string, Layer>(before.layers.map((l) => [l.id, l]));
  return after.layers.filter((l) => {
    const was = old.get(l.id);
    return isText(l) && isText(was) && was !== l && typeOf(was) !== typeOf(l);
  }).map((l) => l.id);
}

function drawNow(): void {
  if (frameHandle && typeof cancelAnimationFrame !== "undefined") cancelAnimationFrame(frameHandle);
  frameHandle = 0;
  drawAll();
}

/** Show a text layer with other settings, here only (null: as it is). The engine is not asked. */
export function tryText(id: string, props: Partial<TextProps> | null): void {
  if (props) {
    trying.set(id, props);
    schedule();
    return;
  }
  if (!trying.delete(id)) return;
  lastDrawn.delete(id);
  if (covered(id)) return schedule(); // still typed into, or waiting for the engine: drawn here
  release();
  const doc = useApp.getState().doc;
  const frame = shown.get(id);
  if (sink && doc && frame && !held.has(id) && current(id, frame)) {
    sink.compositor.setLayerFrame(frame, doc);
    sink.invalidate();
  }
}

/** A text layer was changed by an edit numbered `seq`: draw it here until the engine has it. */
export function noteTextChange(id: string, seq: number): void {
  waiting.set(id, seq);
  schedule();
}

/** The layer being typed into, drawn here for as long as the edit lasts. */
export function setPreviewEditing(id: string | null): void {
  if (editingId && editingId !== id) {
    // the engine's picture may be ready already
    if (!waiting.has(editingId)) waiting.set(editingId, useApp.getState().lastSeq);
  }
  editingId = id;
  schedule();
  release();
}

const wanted = (id: string) => id === editingId || waiting.has(id) || trying.has(id);
const covered = (id: string) => wanted(id) && !undrawable.has(id);

/** Whether a frame from the engine is kept back (the canvas then does not show it). */
export function holdFrame(frame: Frame): boolean {
  const id = frame.header.layer;
  if (!covered(id) || !current(id, frame)) {
    if (!covered(id)) return note(frame);
    held.set(id, frame);
    return true;
  }
  waiting.delete(id);
  held.delete(id);
  return note(frame);
}

/** A text layer's engine frame going on screen: kept, to put back after a try. */
function note(frame: Frame): false {
  if (isText(useApp.getState().doc?.layers.find((l) => l.id === frame.header.layer))) shown.set(frame.header.layer, frame);
  return false;
}

/** Whether a frame from the engine shows the layer as it now is (and it is not being typed into). */
function current(id: string, frame: Frame): boolean {
  if (covered(id) && (id === editingId || trying.has(id))) return false;
  const state = useApp.getState();
  const seq = waiting.get(id) ?? 0;
  return state.lastAck >= seq && frame.header.key === state.renderKeys[id];
}

/** Show any kept-back frame that has become current. */
function release(): void {
  if (!sink) return;
  const doc = useApp.getState().doc;
  for (const [id, frame] of [...held]) {
    if (!doc || !current(id, frame)) continue;
    held.delete(id);
    shown.set(id, frame);
    waiting.delete(id);
    sink.compositor.setLayerFrame(frame, doc);
    sink.invalidate();
  }
}

function schedule(): void {
  if (!frameHandle && typeof requestAnimationFrame !== "undefined") frameHandle = requestAnimationFrame(drawAll);
}

function drawAll(): void {
  frameHandle = 0;
  const doc = useApp.getState().doc;
  if (!sink || !doc) return;
  const drawn = new Map<string, string>();
  for (const l of doc.layers) {
    if (!isText(l) || !wanted(l.id)) continue;
    const tried = trying.get(l.id);
    const layer = tried ? { ...l, ...tried } : l;
    const key = drawOne(layer, doc.canvas);
    if (key) drawn.set(layer.id, key);
  }
  lastDrawn = drawn;
}

/** Draw one text layer for the region on screen. Returns what was drawn, or null if it is not ready. */
function drawOne(layer: TextLayer, canvas: { width_px: number; height_px: number; dpi: number }): string | null {
  const doc = useApp.getState().doc!;
  const view = sink!.view();
  const region = wantedRegion(doc, view);
  const list = fontState().list;
  if (!list) void loadFontList().then(schedule);
  if (!region || !list) return null;
  const { face } = resolveFace(list, layer.font, layer.style);
  if (!face) return null;
  if (faceFailed(face.id) !== undrawable.has(layer.id)) {
    // the page cannot draw this face (or now can): the engine's frames take over (or give way)
    if (faceFailed(face.id)) undrawable.add(layer.id);
    else undrawable.delete(layer.id);
    queueMicrotask(release);
  }
  if (undrawable.has(layer.id)) return null;
  const metrics = metricsOf(face.id);
  if (!metrics || !fontState().loaded.has(face.id)) {
    void readyFace(face.id).then(schedule);
    return null;
  }
  const look = JSON.stringify([layer, region]);
  if (lastDrawn.get(layer.id) === look) return look;
  const lay = layoutText(layer, metrics, canvas.dpi);
  const pixels = drawText(layer, lay, face.id, textToRegion(layer.transform, unitOf(canvas), region), region.width, region.height);
  serial += 1;
  const frame: Frame = {
    header: { kind: "layer", layer: layer.id, req: -1, key: `preview-${serial}`, width: region.width, height: region.height, region, final: false, toLocal: localAffine(layer.transform), transform: layer.transform },
    pixels,
  };
  sink!.compositor.setLayerFrame(frame, doc);
  sink!.invalidate();
  return look;
}
