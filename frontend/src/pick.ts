// The Move tool's auto-select (as in Photoshop): a click selects the topmost shown layer that has
// pixels under the pointer, then the drag moves it.
import type { PickMode } from "./multi";
import type { Doc, Layer } from "./protocol";
import { layerGroups } from "./targetView";

/** Below this alpha a pixel counts as empty. */
const MIN_ALPHA = 0.05;

/**
 * The topmost visible layer of `doc` (the doc as the canvas shows it) with pixels where `alphaAt`
 * looks. `alphaAt` gets a doc holding one layer and returns the alpha there (0-1).
 */
export function layerUnder(doc: Doc, alphaAt: (one: Doc) => number): string | null {
  const alphaOf = (layer: Layer) => alphaAt({ ...doc, layers: [{ ...layer, visible: true, clip: false }] });
  const groups = layerGroups(doc.layers);
  for (let g = groups.length - 1; g >= 0; g--) {
    const { base, clipped } = groups[g];
    for (let i = clipped.length - 1; i >= -1; i--) {
      const layer = i >= 0 ? clipped[i] : base;
      if (!layer.visible) continue;
      // a clipped layer shows only where the layer it clips to has pixels too
      if (alphaOf(layer) > MIN_ALPHA && (i < 0 || alphaOf(base) > MIN_ALPHA)) return layer.id;
    }
  }
  return null;
}

/** What a press with the Move tool does to the selection: null leaves it as it is. */
export function clickPick(selected: readonly string[], under: string | null, shift: boolean): { id: string; mode: PickMode } | null {
  if (!under || selected.includes(under)) return null;
  return { id: under, mode: shift ? "toggle" : "only" };
}
