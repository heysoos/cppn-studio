// The Move tool's auto-select (as in Photoshop): a click selects the topmost shown layer under the
// pointer, then the drag moves it. What lies on top of a network is what one usually moves, so it
// is easy to hit: a text layer anywhere in its text box, a pixel or image layer on its pixels or a
// few screen pixels from them. A network or fill layer covers the canvas, so it is picked only when
// nothing else is there.
import type { PickMode } from "./multi";
import type { Doc, Layer } from "./protocol";
import { layerGroups } from "./targetView";

/** Below this alpha a pixel counts as empty. */
const MIN_ALPHA = 0.05;

/** How the canvas is read for a layer, each given a doc holding just that layer. */
export type Probe = {
  /** the alpha (0-1) right under the pointer */
  at: (one: Doc) => number;
  /** the most alpha within a few screen pixels of the pointer */
  near: (one: Doc) => number;
  /** whether the pointer is inside a text layer's text box (laid out and placed); null while it is not known */
  inBox: (layer: Layer) => boolean | null;
};

/** Whether a layer fills the canvas (a network or a fill), and so is picked only when nothing else is there. */
export function coversCanvas(layer: Layer): boolean {
  return layer.kind === "cppn" || (layer.kind as string) === "fill"; // a fill layer (an engine kind the UI has no type for yet)
}

/** The layer of `doc` (the doc as the canvas shows it) that a Move-tool click at the probed spot picks. */
export function layerUnder(doc: Doc, probe: Probe): string | null {
  const one = (layer: Layer): Doc => ({ ...doc, layers: [{ ...layer, visible: true, clip: false }] });
  const hits = (layer: Layer): boolean => {
    if (layer.kind === "text") {
      const inside = probe.inBox(layer);
      if (inside !== null) return inside;
    }
    return (coversCanvas(layer) ? probe.at : probe.near)(one(layer)) > MIN_ALPHA;
  };
  const groups = layerGroups(doc.layers);
  for (const covering of [false, true]) {
    for (let g = groups.length - 1; g >= 0; g--) {
      const { base, clipped } = groups[g];
      for (let i = clipped.length - 1; i >= -1; i--) {
        const layer = i >= 0 ? clipped[i] : base;
        if (!layer.visible || coversCanvas(layer) !== covering) continue;
        // a clipped layer shows only where the layer it clips to has pixels too
        if (hits(layer) && (i < 0 || hits(base))) return layer.id;
      }
    }
  }
  return null;
}

/** What a press with the Move tool does to the selection: null leaves it as it is. */
export function clickPick(selected: readonly string[], under: string | null, shift: boolean): { id: string; mode: PickMode } | null {
  if (!under || selected.includes(under)) return null;
  return { id: under, mode: shift ? "toggle" : "only" };
}
