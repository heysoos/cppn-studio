// File and edit actions shared by the menus and keyboard shortcuts.
import { applyBox, boxOpen, cancelBox, openBox } from "./canvasBox/state";
import { create } from "zustand";
import { brushTarget } from "./layers/kinds";
import { mergedAway, showingArtwork, toMerge } from "./layers/merge";
import { placeHeld, putBack, takeHold } from "./layers/placing";
import { isGroup, MAX_NESTING, orderOf } from "./layers/tree";
import { planCopies, type Copy } from "./multi";
import { pick, send, uploadAsset } from "./net/socket";
import { showClearing } from "./render/clearing";
import { canvasRect } from "./render/scheduler";
import { chosen, heldByMerge, isMerging, mergeGroups, MERGING, newGestureId, noteRedo, selectedLayer, selectedLayers, useApp, type AppState, type Tool } from "./state/store";
import { applyLocal, groupName } from "./state/applyCmd";
import { invertSelection, picturesOf } from "./state/selection";
import { leaveQuick } from "./state/quick";
import { quickOn } from "./state/quickMode";
import { whenSelected } from "./state/selecting";
import { commitText } from "./text/session";
import type { Command } from "./protocol";

/** A question: Cancel, the action named on its button (`ok`, the default: Enter), and optionally a
 * third answer (`other`, before Cancel). `enter: false` for an action Enter must never take. */
export type Confirm = { title: string; text: string; ok: string; other?: string; enter?: boolean; resolve: (answer: boolean | "other") => void };

export const useUi = create<{ dialog: null | "new" | "export" | "canvas" | "effects" | "palette" | "equations" | "paint-fg" | "paint-bg" | "paint-gradient"; confirm: Confirm | null; open: (dialog: null | "new" | "export" | "canvas" | "effects" | "palette" | "equations" | "paint-fg" | "paint-bg" | "paint-gradient") => void }>()((set) => ({
  dialog: null,
  confirm: null,
  open: (dialog) => set({ dialog }),
}));

function question(title: string, text: string, ok: string, more: { other?: string; enter?: boolean } = {}): Promise<boolean | "other"> {
  return new Promise((resolve) => {
    useUi.setState({
      confirm: {
        title,
        text,
        ok,
        ...more,
        resolve: (answer) => {
          useUi.setState({ confirm: null });
          resolve(answer);
        },
      },
    });
  });
}

export async function ask(title: string, text: string, ok: string, enter = true): Promise<boolean> {
  return (await question(title, text, ok, { enter })) === true;
}

/** The answer a key gives the open question: Enter the default button, Esc Cancel. */
export function confirmKey(key: string, confirm: { enter?: boolean }): boolean | undefined {
  if (key === "Escape") return false;
  if (key === "Enter" && confirm.enter !== false) return true;
  return undefined;
}

/** The box round the canvas (Ctrl+Alt+C): an open free transform is left first, and Quick mask ends. */
export function transformCanvas(): void {
  if (boxOpen()) return;
  afterTransform(() => {
    if (useApp.getState().quick) leaveQuick();
    openBox();
  });
}

/** Leaving an open free transform, or the canvas box, asks first, as in Photoshop: Apply commits it, Don't Apply reverts
 * the layers, Cancel stays in it. True when the transform is over (or there was none). */
export async function leaveTransform(): Promise<boolean> {
  if (boxOpen()) {
    const answer = await question("Apply the canvas size?", "`Enter`: apply · `Esc`: cancel", "Apply", { other: "Don't Apply" });
    if (answer === false) return false;
    if (answer === "other") cancelBox();
    else applyBox();
  }
  if (!useApp.getState().transforming) return true;
  const answer = await question("Apply the transformation?", "`Enter`: apply · `Esc`: cancel", "Apply", { other: "Don't Apply" });
  if (answer === false || !useApp.getState().transforming) return answer !== false;
  if (answer === "other") useApp.getState().cancelTransform();
  else useApp.getState().setTransforming(false);
  return true;
}

/** Runs `run` now, or, during a free transform, once the transform is applied or dropped. */
export function afterTransform(run: () => void): void {
  if (!useApp.getState().transforming && !boxOpen()) return run();
  void leaveTransform().then((done) => done && run());
}

/** A tool picked by the user (tool bar, key, a mask or paint button): asks during a transform. */
export function chooseTool(tool: Tool, then?: () => void): void {
  afterTransform(() => {
    useApp.getState().setTool(tool);
    then?.();
  });
}

let passedClean = false; // the document was saved when it was last checked, so nothing was asked

/** True when it is safe to replace the current document. */
async function mayDiscard(): Promise<boolean> {
  if (!(await leaveTransform())) return false;
  const { project } = useApp.getState();
  passedClean = !project.dirty;
  if (passedClean) return true;
  return ask("Discard unsaved changes?", `${project.name} has changes that have not been saved.`, "Discard changes", false);
}

/** Replaces the document once a file or a size is chosen. A run going on may have made it unsaved since
 * it was checked: then it asks now. */
export async function replaceDocument(message: { type: "open"; path: string } | { type: "new"; width: number; height: number; dpi: number; background: string | null }): Promise<void> {
  if (!passedClean || (await mayDiscard())) sendReplacing(message);
}

/** Another document comes: Quick mask ends, and selections kept from this one go if their pictures do. */
function sendReplacing(message: object): void {
  leaveQuick();
  const { copiedFrom, lastSelection } = useApp.getState();
  if (copiedFrom && picturesOf(copiedFrom).length) useApp.setState({ copiedFrom: null });
  if (lastSelection && picturesOf(lastSelection).length) useApp.setState({ lastSelection: null });
  send(message);
}

export async function newProject(): Promise<void> {
  if (await mayDiscard()) useUi.getState().open("new");
}

export async function openProject(): Promise<void> {
  if (!(await mayDiscard())) return;
  const path = await pick("open");
  if (path) await replaceDocument({ type: "open", path });
}

export async function openRecent(path: string): Promise<void> {
  if (await mayDiscard()) sendReplacing({ type: "open", path });
}

export async function saveProjectAs(): Promise<void> {
  if (!(await leaveTransform())) return;
  const { project } = useApp.getState();
  const path = await pick("save", project.name.endsWith(".cppn") ? project.name : `${project.name}.cppn`);
  if (path) send({ type: "save", path });
}

export async function saveProject(): Promise<void> {
  if (!(await leaveTransform())) return;
  if (useApp.getState().project.path) send({ type: "save" });
  else await saveProjectAs();
}

export function openExport(): void {
  afterTransform(() => useUi.getState().open("export"));
}

/** Undo; during a free transform it takes the transform back to where it began and stays in it,
 * as Photoshop's undo steps back inside the transform. */
export function undo(): void {
  if (boxOpen()) return cancelBox();
  const state = useApp.getState();
  if (!state.transforming) return state.goStep({ type: "undo" });
  const edit = state.transformEdit;
  for (const cmd of edit ? putBack(edit.held) : []) state.sendCmd(cmd, edit!.gesture);
}

/** Redo: nothing to redo inside a free transform. */
export function redo(): void {
  if (useApp.getState().transforming || boxOpen()) return;
  noteRedo();
  useApp.getState().goStep({ type: "redo" });
}

export function duplicateSelected(): void {
  const state = useApp.getState();
  if (state.transforming || heldByMerge(state.selectedIds)) return; // greyed out during a free transform, as in Photoshop
  copyLayers(state.selectedIds, newGestureId());
}

/** Duplicate layers in place (the main one last) and select the copies, which show at once. */
export function copyLayers(ids: string[], gesture: string): Copy[] {
  const { doc, sendCmd } = useApp.getState();
  const made = planCopies(doc?.layers ?? [], ids, () => `copy-${newGestureId()}`);
  if (!made.length) return made;
  useApp.setState((state) => chosen(state, ids)); // the copies take the selection over from their sources
  sendCmd({ op: "duplicate_layers", copies: made.map(({ source, ...copy }) => ({ id: source, ...copy })) }, gesture);
  return made;
}

/** Take copies back in the gesture that made them, which leaves no undo step, and select `selected` again. */
export function dropCopies(made: Copy[], gesture: string, selected: string[]): void {
  for (const { copy } of made) useApp.getState().sendCmd({ op: "remove_layer", id: copy }, gesture);
  useApp.setState((state) => chosen(state, selected));
}

/** Ctrl+C. With a selection: the pixels inside it of the selected layer as it looks (of its mask
 * when the brush is on the mask). `merged` (Ctrl+Shift+C): everything that shows, inside the
 * selection or the whole canvas. Without a selection: the selected layers whole, with their weights,
 * original, training settings and mask. */
export function copySelected(merged = false): void {
  const state = useApp.getState();
  const layers = selectedLayers(state);
  const layer = selectedLayer(state);
  if (!state.doc || heldByMerge(layers.map((each) => each.id))) return; // by the time they are copied they are gone
  if (merged) {
    const r = canvasRect(state.doc);
    const selection = state.selection ?? { shape: "rect" as const, box: [r.x0, r.y0, r.x1, r.y1] as [number, number, number, number] };
    state.send({ type: "copy", layers: layer ? [layer.id] : [], selection, on: "layer", merged: true });
    useApp.setState({ copiedFrom: state.selection }); // the whole canvas, copied without one, is not selected on paste
    return;
  }
  if (state.selection && layer) {
    const on = brushTarget(layer, state.brush.on) === "mask" ? "mask" : "layer";
    state.send({ type: "copy", layers: [layer.id], selection: state.selection, on });
    useApp.setState({ copiedFrom: state.selection });
    return;
  }
  if (!layers.length) return;
  state.send({ type: "copy", layers: layers.map((each) => each.id) });
  useApp.setState({ copiedFrom: null });
}

/** Delete inside the selection, on the selected layer: its pixels, or its mask as the brush is set.
 * A layer with no pixels of its own (a CPPN, text, an imported image) is hidden there by its mask. */
export function clearInside(state: AppState): void {
  const layer = selectedLayer(state);
  if (!layer || !state.selection || heldByMerge([layer.id])) return;
  const on = brushTarget(layer, state.brush.on) === "mask" ? "mask" : "layer";
  state.sendCmd({ op: "clear", id: layer.id, on, selection: state.selection });
  showClearing(layer.id, on, state.selection); // on screen now, not when the engine's picture comes
}

/** Ctrl+X: copy the selection, then clear it (one undo step: the copy is not an edit). Not in Quick mask, where keys work on the mask. */
export function cutSelected(): void {
  const state = useApp.getState();
  if (state.quick) return;
  if (!state.selection) {
    state.notify("Select an area to cut with the Marquee, `M`.", "info");
    return;
  }
  if (!selectedLayer(state)) return;
  copySelected();
  clearInside(useApp.getState());
}

/** Add the copied layers, or copied pixels, above the selected one. The engine says so when nothing was copied. */
export function pasteLayers(): void {
  whenSelected(pasteNow); // (a copy just before it may have waited)
}

function pasteNow(): void {
  const state = useApp.getState();
  const step = newGestureId();
  state.sendCmd({ op: "paste_layers", above: state.selectedId }, step);
  // pixels land where they were copied from: they are selected, as Photoshop does, in the paste's undo step
  if (state.copiedFrom) state.setSelection(state.copiedFrom, "Paste", step);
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

/** Q, and the button: into Quick mask, or out of it with the mask as the selection. */
export function toggleQuick(): void {
  if (useApp.getState().quick) return leaveQuick();
  afterTransform(() => useApp.setState(quickOn));
}

/** The whole canvas as a selection. */
export function selectAll(label = "Select all"): void {
  const { doc, setSelection } = useApp.getState();
  if (!doc) return;
  const r = canvasRect(doc);
  setSelection({ shape: "rect", box: [r.x0, r.y0, r.x1, r.y1] }, label);
}

/** Invert the selection. In Quick mask nothing selected is an empty mask, which inverts to all of it. */
export function invertSelected(): void {
  whenSelected(() => {
    const { quick, selection, setSelection } = useApp.getState();
    if (selection) setSelection(invertSelection(selection), "Invert selection");
    else if (quick) selectAll("Invert selection");
  });
}

/** Ctrl-click on a layer's picture: select what it shows, or its mask. Shift adds, Alt subtracts, both intersect. */
export function selectPixels(id: string, on: "layer" | "mask", keys: { shiftKey?: boolean; altKey?: boolean } = {}): void {
  const mode = keys.shiftKey ? (keys.altKey ? "intersect" : "add") : keys.altKey ? "subtract" : "new";
  afterTransform(() => useApp.getState().sendCmd({ op: "select_pixels", id, on, mode }));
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

/** Send a merge, which takes the layers `ids` away. One that is not done within a moment says so. */
function sendMerge(cmd: Command, ids: string[]): void {
  useApp.getState().sendCmd(cmd);
  const merging = { seq: useApp.getState().lastSeq, ids };
  useApp.setState({ merging });
  if (ids.length) mergeGroups.push(ids);
  setTimeout(() => {
    const state = useApp.getState();
    if (state.merging === merging && isMerging(state)) state.notify(MERGING, "info");
  }, 300);
}

/** Whether layers can be merged now: not during a drag or a free transform (greyed out, as in
 * Photoshop), nor while a merge is under way. */
function mayMerge(): boolean {
  const state = useApp.getState();
  return !!state.doc && !state.transforming && !state.gestures && !isMerging(state);
}

/** Ctrl+E: the selected layers into one pixel layer, or a single one into the layer below it. */
export function mergeSelected(): void {
  if (!mayMerge()) return;
  const ids = useApp.getState().selectedIds;
  commitText(); // an empty new text goes away
  const state = useApp.getState();
  const layers = state.doc!.layers;
  if (!ids.every((id) => layers.some((l) => l.id === id))) return;
  const taken = toMerge(layers, ids);
  const one = ids.length === 1 && isGroup(layers.find((l) => l.id === ids[0]));
  if (!taken.length) return state.notify(one ? "Nothing in this group shows." : ids.length > 1 ? "Select two or more visible layers to merge." : "No visible layer below to merge into.", "info");
  const gone = mergedAway(layers, taken);
  if (state.maskView && gone.includes(state.maskView)) state.setMaskView(null);
  sendMerge({ op: "merge_layers", ids }, gone);
}

/** Ctrl+Shift+E: everything showing into one pixel layer. */
export function mergeVisible(): void {
  if (!mayMerge()) return;
  commitText();
  const state = useApp.getState();
  const taken = showingArtwork(state.doc!.layers);
  if (taken.length < 2) return state.notify("Fewer than two layers show.", "info");
  const gone = mergedAway(state.doc!.layers, taken, true);
  if (state.maskView && gone.includes(state.maskView)) state.setMaskView(null);
  sendMerge({ op: "merge_visible" }, gone);
}

/** Ctrl+Alt+Shift+E: everything showing as a new pixel layer on top. */
export function stampVisible(): void {
  if (!mayMerge()) return;
  commitText();
  const state = useApp.getState();
  if (!showingArtwork(state.doc!.layers).length) return state.notify("No layer shows.", "info");
  sendMerge({ op: "stamp_visible" }, []);
}

export function deleteSelected(): void {
  const state = useApp.getState();
  if (state.transforming) return; // greyed out during a free transform, as in Photoshop
  const step = newGestureId();
  // a group goes with all it holds
  for (const layer of orderOf(state.doc?.layers ?? []).roots(state.selectedIds)) state.sendCmd({ op: "remove_layer", id: layer.id }, step);
}

/** Move the selected layers by a number of the document's pixels (arrow keys). */
export function nudgeSelected(dx: number, dy: number, gesture: string): void {
  const state = useApp.getState();
  if (!state.doc) return;
  const k = 2 / state.doc.canvas.height_px; // the canvas is 2 units tall
  for (const cmd of placeHeld(takeHold(state.doc, state.selectedIds), { kind: "move", dx: dx * k, dy: dy * k })) state.sendCmd(cmd, gesture);
}

/** Ctrl+G, or the folder button: the selected layers in a new group, which is selected. An empty one when none is. */
export function groupSelected(): void {
  const state = useApp.getState();
  if (!state.doc || state.transforming || state.gestures) return; // greyed out during a free transform, as in Photoshop
  commitText(); // an empty new text goes away
  const { doc, selectedIds, sendCmd, notify } = useApp.getState();
  const cmd: Command = { op: "group", ids: orderOf(doc!.layers).roots(selectedIds).map((l) => l.id), id: `group-${newGestureId()}`, name: groupName(doc!.layers) };
  if (applyLocal(doc!, cmd) === doc) return notify(`Groups nest at most ${MAX_NESTING} deep.`, "info");
  sendCmd(cmd);
}

/** Ctrl+Shift+G: what the selected groups hold, in their place. */
export function ungroupSelected(): void {
  const state = useApp.getState();
  if (!state.doc || state.transforming || state.gestures) return;
  const groups = orderOf(state.doc.layers).roots(state.selectedIds).filter(isGroup);
  const step = newGestureId();
  for (const group of groups) state.sendCmd({ op: "ungroup", id: group.id }, groups.length > 1 ? step : undefined);
}
