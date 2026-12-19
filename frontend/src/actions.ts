// File and edit actions shared by the menus and keyboard shortcuts.
import { create } from "zustand";
import { pick, send } from "./net/socket";
import { newGestureId, selectedLayers, useApp } from "./state/store";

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

/** Remember the selected layers as they are now: weights, original, training settings and mask. */
export function copySelected(): void {
  const state = useApp.getState();
  const layers = selectedLayers(state);
  if (!layers.length) return;
  state.send({ type: "copy", layers: layers.map((layer) => layer.id) });
  state.notify(layers.length === 1 ? `Copied ${layers[0].name}` : `Copied ${layers.length} layers`, "info");
}

/** Add the copied layers above the selected one. The engine says so when nothing was copied. */
export function pasteLayers(): void {
  const state = useApp.getState();
  state.sendCmd({ op: "paste_layers", above: state.selectedId });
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
