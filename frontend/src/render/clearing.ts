// Delete in a selection shows on the canvas at once, before the engine's picture with it arrives:
// the canvas registers how it shows it, and the action that sends the command asks for it.
import type { Layer } from "../protocol";
import type { Selection } from "../state/selection";

type Show = (layer: string, on: "layer" | "mask", selection: Selection) => void;
let shower: Show | null = null;

export function onClearing(show: Show): () => void {
  shower = show;
  return () => {
    if (shower === show) shower = null;
  };
}

/** Show the selection cleared from `layer` (call right after the clear command is sent). */
export function showClearing(layer: string, on: "layer" | "mask", selection: Selection): void {
  shower?.(layer, on, selection);
}

/** What a clear changes on screen: a paint layer's own pixels, or else the layer's mask (which a
 * layer without one gets from the engine, all white but the selection: drawn the same now). */
export function clearedOn(layer: Layer, on: "layer" | "mask"): "layer" | "mask" {
  return on === "layer" && layer.kind === "image" && !!layer.paint ? "layer" : "mask";
}
