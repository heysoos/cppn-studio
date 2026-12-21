// Keyboard shortcuts. Typing in a field never triggers one.
import { chooseTool, clearInside, copySelected, cutSelected, deleteSelected, duplicateSelected, newProject, nudgeSelected, openExport, openProject, redo, saveProject, saveProjectAs, undo, useUi } from "../actions";
import { pasteSoon } from "./clipboard";
import { brushTarget } from "../layers/kinds";
import { brushKey, colourKey, type Brush } from "../state/brush";
import { invertSelection, moveSelection } from "../state/selection";
import { canvasRect } from "../render/scheduler";
import { newGestureId, paints, selectedLayer, useApp, type AppState, type Tool } from "../state/store";
import { describe, isTextEntry, keepsArrowKeys } from "./keys";

const TOOLS: Record<string, Tool> = { v: "move", h: "hand", b: "brush", e: "eraser", m: "marquee", g: "fill", t: "text" };
const ARROWS: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const NUDGE_GROUP_MS = 600;

let nudge = { gesture: "", at: 0 };


/** Whether the brush is painting the selected layer's mask. */
function onMask(state: AppState): boolean {
  const layer = selectedLayer(state);
  return !!layer && brushTarget(layer, state.brush.on) === "mask";
}

/** Whether the colour pair is Hide and Reveal now: a painting tool, on a layer's mask. */
export function colourOnMask(state: AppState): boolean {
  return (paints(state.tool) || state.tool === "fill") && onMask(state);
}

export function onShortcut(event: KeyboardEvent): void {
  const ui = useUi.getState();
  const state = useApp.getState();
  const focused = describe(event.target);
  if ((focused && isTextEntry(focused)) || ui.dialog || ui.confirm || state.recovery || !state.doc) return;
  const mod = event.ctrlKey || event.metaKey;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  let handled = true;
  let native = false; // copy, cut and paste let the browser's clipboard event follow (input/clipboard.ts)
  let change: Partial<Brush> | null = null;

  if (mod && key === "z") (event.shiftKey ? redo : undo)();
  else if (mod && key === "y") redo();
  else if (mod && key === "s") void (event.shiftKey ? saveProjectAs : saveProject)();
  else if (mod && key === "o") void openProject();
  else if (mod && key === "n") void newProject();
  else if (mod && key === "e") openExport();
  else if (mod && event.shiftKey && key === "d" && state.lastSelection) state.setSelection(state.lastSelection, "Reselect");
  else if (mod && key === "d" && state.selection) state.setSelection(null, "Deselect");
  else if (mod && key === "a") {
    const r = canvasRect(state.doc);
    state.setSelection({ shape: "rect", box: [r.x0, r.y0, r.x1, r.y1] }, "Select all");
  } else if (mod && event.shiftKey && key === "i" && state.selection) state.setSelection(invertSelection(state.selection), "Invert selection");
  else if (mod && key === "d") duplicateSelected();
  else if (mod && key === "t") state.setTransforming(!state.transforming);
  else if (!mod && state.transforming && key === "Escape") state.cancelTransform();
  else if (!mod && state.transforming && key === "Enter") state.setTransforming(false);
  else if (!mod && key === "Escape" && state.eyedropper) state.setEyedropper(null);
  else if (!mod && key === "Escape" && state.selection) state.setSelection(null, "Deselect");
  else if (!mod && key === "Escape" && state.solo.length) state.setSolo([]);
  else if (mod && key === "c") {
    copySelected(event.shiftKey);
    native = true;
  } else if (mod && key === "x") {
    cutSelected();
    native = true;
  } else if (mod && key === "v") {
    pasteSoon();
    native = true;
  }
  else if (mod && key === "0") state.requestFit();
  else if (!mod && (key === "Delete" || key === "Backspace") && state.selection) clearInside(state);
  else if (!mod && (key === "Delete" || key === "Backspace")) deleteSelected();
  else if (!mod && (change = colourKey(state.brush, key, colourOnMask(state)))) state.setBrush(change);
  else if (!mod && TOOLS[key]) chooseTool(TOOLS[key]);
  else if (!mod && paints(state.tool) && (change = brushKey(state.brush, key, event.shiftKey, onMask(state), state.tool))) state.setBrush(change);
  else if (!mod && ARROWS[key] && state.tool === "marquee") {
    // with the marquee, the arrows move the selection, never the layer
    const step = (event.shiftKey ? 10 : 1) / state.viewport.zoom;
    const now = Date.now();
    if (now - nudge.at > NUDGE_GROUP_MS) nudge.gesture = newGestureId();
    nudge.at = now; // a run of nudges is one undo step, as it is for a layer
    if (state.selection) state.setSelection(moveSelection(state.selection, ARROWS[key][0] * step, ARROWS[key][1] * step), "Move selection", nudge.gesture);
  } else if (!mod && ARROWS[key] && !(focused && keepsArrowKeys(focused))) {
    const now = Date.now();
    if (now - nudge.at > NUDGE_GROUP_MS) nudge.gesture = newGestureId();
    nudge.at = now;
    const step = event.shiftKey ? 10 : 1;
    // in transform mode a nudge is part of the transform, which Esc takes back whole
    nudgeSelected(ARROWS[key][0] * step, ARROWS[key][1] * step, state.transformEdit?.gesture ?? nudge.gesture);
  } else handled = false;

  if (handled && !native) event.preventDefault();
}
