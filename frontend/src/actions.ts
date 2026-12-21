// File and edit actions shared by the menus and keyboard shortcuts.
import { create } from "zustand";
import { brushTarget } from "./layers/kinds";
import { pick, send, uploadAsset } from "./net/socket";
import { showClearing } from "./render/clearing";
import { canvasRect } from "./render/scheduler";
import { newGestureId, selectedLayer, selectedLayers, useApp, type AppState } from "./state/store";
import type { Selection } from "./state/selection";

type Confirm = { title: string; text: string; ok: string; resolve: (ok: boolean) => void };

export const useUi = create<{ dialog: null | "new" | "export" | "canvas" | "effects" | "palette" | "equations" | "paint-fg" | "paint-bg" | "paint-gradient"; confirm: Confirm | null; open: (dialog: null | "new" | "export" | "canvas" | "effects" | "palette" | "equations" | "paint-fg" | "paint-bg" | "paint-gradient") => void }>()((set) => ({
  dialog: null,
  confirm: null,
  open: (dialog) => set({ dialog }),
}));

export function ask(title: string, text: string, ok: string): Promise<boolean> {
  return new Promise((resolve) => {
    useUi.setState({
      confirm: {
        title,
        text,
        ok,
        resolve: (answer) => {
          useUi.setState({ confirm: null });
          resolve(answer);
        },
      },
    });
  });
}

/** True when it is safe to replace the current document. */
async function mayDiscard(): Promise<boolean> {
  const { project } = useApp.getState();
  if (!project.dirty) return true;
  return ask("Discard unsaved changes?", `${project.name} has changes that have not been saved.`, "Discard changes");
}

export async function newProject(): Promise<void> {
  if (await mayDiscard()) useUi.getState().open("new");
}

export async function openProject(): Promise<void> {
  if (!(await mayDiscard())) return;
  const path = await pick("open");
  if (path) send({ type: "open", path });
}

export async function openRecent(path: string): Promise<void> {
  if (await mayDiscard()) send({ type: "open", path });
}

export async function saveProjectAs(): Promise<void> {
  const { project } = useApp.getState();
  const path = await pick("save", project.name.endsWith(".cppn") ? project.name : `${project.name}.cppn`);
  if (path) send({ type: "save", path });
}

export async function saveProject(): Promise<void> {
  if (useApp.getState().project.path) send({ type: "save" });
  else await saveProjectAs();
}

export const undo = () => send({ type: "undo" });
export const redo = () => send({ type: "redo" });

export function duplicateSelected(): void {
  const state = useApp.getState();
  const step = newGestureId();
  for (const layer of selectedLayers(state)) state.sendCmd({ op: "duplicate_layer", id: layer.id }, step);
}

/** Ctrl+C. With a selection: the pixels inside it of the selected layer as it looks (of its mask
 * when the brush is on the mask). `merged` (Ctrl+Shift+C): everything that shows, inside the
 * selection or the whole canvas. Without a selection: the selected layers whole, with their weights,
 * original, training settings and mask. */
/** The selection the last copy of pixels came from: a paste puts them back there, and selects them. */
let copiedFrom: Selection | null = null;

export function copySelected(merged = false): void {
  const state = useApp.getState();
  const layers = selectedLayers(state);
  const layer = selectedLayer(state);
  if (!state.doc) return;
  if (merged) {
    const r = canvasRect(state.doc);
    const selection = state.selection ?? { shape: "rect" as const, box: [r.x0, r.y0, r.x1, r.y1] as [number, number, number, number] };
    state.send({ type: "copy", layers: layer ? [layer.id] : [], selection, on: "layer", merged: true });
    copiedFrom = state.selection; // the whole canvas, copied without one, is not selected on paste
    state.notify(state.selection ? "Copied the selection, merged" : "Copied the canvas, merged", "info");
    return;
  }
  if (state.selection && layer) {
    const on = brushTarget(layer, state.brush.on) === "mask" ? "mask" : "layer";
    state.send({ type: "copy", layers: [layer.id], selection: state.selection, on });
    copiedFrom = state.selection;
    state.notify(on === "mask" ? `Copied the selection of ${layer.name}'s mask` : `Copied the selection of ${layer.name}`, "info");
    return;
  }
  if (!layers.length) return;
  state.send({ type: "copy", layers: layers.map((each) => each.id) });
  copiedFrom = null;
  state.notify(layers.length === 1 ? `Copied ${layers[0].name}` : `Copied ${layers.length} layers`, "info");
}

/** Delete inside the selection, on the selected layer: its pixels, or its mask as the brush is set.
 * A layer with no pixels of its own (a CPPN, text, an imported image) is hidden there by its mask. */
export function clearInside(state: AppState): void {
  const layer = selectedLayer(state);
  if (!layer || !state.selection) return;
  const on = brushTarget(layer, state.brush.on) === "mask" ? "mask" : "layer";
  state.sendCmd({ op: "clear", id: layer.id, on, selection: state.selection });
  showClearing(layer.id, on, state.selection); // on screen now, not when the engine's picture comes
}

/** Ctrl+X: copy the selection, then clear it (one undo step: the copy is not an edit). */
export function cutSelected(): void {
  const state = useApp.getState();
  if (!state.selection) {
    state.notify("Select an area to cut (M)", "info");
    return;
  }
  if (!selectedLayer(state)) return;
  copySelected();
  clearInside(useApp.getState());
}

/** Add the copied layers, or copied pixels, above the selected one. The engine says so when nothing was copied. */
export function pasteLayers(): void {
  const state = useApp.getState();
  state.sendCmd({ op: "paste_layers", above: state.selectedId });
  // pixels land where they were copied from: they are selected, as Photoshop does
  if (copiedFrom) state.setSelection(copiedFrom);
}

/** Images pasted from another app: each a new image layer above the selected one, one undo step. */
export async function pasteImages(files: File[]): Promise<void> {
  const step = newGestureId();
  for (const file of files) {
    try {
      const asset = await uploadAsset(file);
      const { selectedId, sendCmd } = useApp.getState();
      sendCmd({ op: "add_image", asset: asset.id, ...(selectedId ? { above: selectedId } : {}) }, step);
    } catch (error) {
      useApp.getState().notify((error as Error).message, "error");
    }
  }
}

/** Turn a live layer into pixels at the canvas's full resolution. A big canvas takes a while. */
export function rasterize(id: string): void {
  const state = useApp.getState();
  const layer = state.doc?.layers.find((l) => l.id === id);
  if (!layer) return;
  state.notify(`Rasterizing ${layer.name}…`, "info");
  state.sendCmd({ op: "rasterize_layer", id });
}

/** Bake a layer's mask into its pixels. A live layer is rasterized first, which takes a while. */
export function applyMask(id: string): void {
  const state = useApp.getState();
  const layer = state.doc?.layers.find((l) => l.id === id);
  if (!layer) return;
  state.notify(`Applying the mask of ${layer.name}…`, "info");
  state.sendCmd({ op: "apply_mask", id });
}

export function deleteSelected(): void {
  const state = useApp.getState();
  const step = newGestureId();
  for (const layer of selectedLayers(state)) state.sendCmd({ op: "remove_layer", id: layer.id }, step);
}

/** Move the selected layer by a number of screen pixels (arrow keys). */
export function nudgeSelected(dx: number, dy: number, gesture: string): void {
  const state = useApp.getState();
  const k = 1 / state.viewport.zoom;
  for (const layer of selectedLayers(state)) state.sendCmd({ op: "set_layer", id: layer.id, props: { transform: { tx: layer.transform.tx + dx * k, ty: layer.transform.ty + dy * k } } }, gesture);
}
