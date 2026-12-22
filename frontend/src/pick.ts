// The Move tool's auto-select (as in Photoshop): a click selects the topmost shown layer under the
// pointer, then the drag moves it. What lies on top of a network is what one usually moves, so it
// is easy to hit: a text layer anywhere in its text box, a pixel or image layer on its pixels or a
// few screen pixels from them. A network or fill layer covers the canvas, so it is picked only when
// nothing else is there.
import type { PickMode } from "./multi";
import type { Doc, Layer } from "./protocol";
import { unitsOf, type Node, type ShownDoc, type Unit } from "./layers/stack";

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

/** The layer of `doc` (the doc as the canvas shows it) that a Move-tool click at the probed spot picks. Never a
 *  group: what lies in a selected one is moved with it (see clickPick). */
export function layerUnder(doc: ShownDoc, probe: Probe): string | null {
  /** The layer alone, cut by the masks of the groups around it. */
  const one = (layer: Layer, around: Layer[]): Doc => {
    const masked = around.filter((g) => g.mask);
    const into = (i: number) => (masked[i] ? { group: masked[i].id } : { group: undefined });
    return { ...doc, layers: [{ ...layer, visible: true, clip: false, ...into(0) }, ...masked.map((g, i) => ({ ...g, visible: true, opacity: 1, clip: false, blend: "normal", effects: [], ...into(i + 1) }))] };
  };
  const hits = (layer: Layer, around: Layer[]): boolean => {
    if (layer.kind === "text") {
      const inside = probe.inBox(layer);
      if (inside !== null) return inside;
    }
    return (coversCanvas(layer) ? probe.at : probe.near)(one(layer, around)) > MIN_ALPHA;
  };
  /** Whether a layer, or anything a group holds, is there. */
  const there = (node: Node, around: Layer[]): boolean =>
    node.layer.visible && (node.how === "layer" ? hits(node.layer, around) : node.kids.some((u) => there(u.base, [node.layer, ...around]) || u.clipped.some((c) => there(c, [node.layer, ...around]) && there(u.base, [node.layer, ...around]))));
  const topmost = (units: Unit[], around: Layer[], covering: boolean): string | null => {
    const found = (node: Node): string | null => {
      const { layer } = node;
      if (!layer.visible) return null;
      if (node.how !== "layer") return topmost(node.kids, [layer, ...around], covering);
      return coversCanvas(layer) === covering && hits(layer, around) ? layer.id : null;
    };
    for (let g = units.length - 1; g >= 0; g--) {
      const { base, clipped, draws, shape } = units[g];
      for (let i = clipped.length - 1; i >= 0; i--) {
        const id = found(clipped[i]);
        // a clipped layer shows only where the layer it clips to has pixels too
        if (id && there(shape ?? base, around)) return id;
      }
      const id = draws ? found(base) : null;
      if (id) return id;
    }
    return null;
  };
  const units = unitsOf(doc);
  return topmost(units, [], false) ?? topmost(units, [], true);
}

/** What a press with the Move tool does to the selection: null leaves it as it is. `around`: the groups the layer
 *  under the pointer is in; with one of them selected, the press takes hold of that group. */
export function clickPick(selected: readonly string[], under: string | null, shift: boolean, around: readonly string[] = []): { id: string; mode: PickMode } | null {
  if (!under || [under, ...around].some((id) => selected.includes(id))) return null;
  return { id: under, mode: shift ? "toggle" : "only" };
}
