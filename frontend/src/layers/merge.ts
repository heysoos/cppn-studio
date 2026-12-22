// Which layers Merge, Merge visible and Stamp visible take: the twin of app/merge.py, so that the menu
// greys out what the engine would refuse.
import type { Layer } from "../protocol";
import { layerGroups } from "../targetView";

/** The layers that show, bottom first: id -> whether it is part of the target rather than of the
 * artwork. What is clipped to a hidden layer is hidden too, and belongs where that layer does. */
function showing(layers: Layer[]): Map<string, boolean> {
  const out = new Map<string, boolean>();
  for (const { base, clipped } of layerGroups(layers)) for (const l of [base, ...clipped]) if (base.visible && l.visible) out.set(l.id, base.target);
  return out;
}

/** The layers that merging `ids` takes, bottom first; none when there is nothing to merge. One layer
 * merges into the one below it. Hidden layers stay, and so do targets picked along with artwork. */
export function toMerge(layers: Layer[], ids: string[]): string[] {
  const shown = showing(layers);
  if (ids.length === 1) {
    const at = layers.findIndex((l) => l.id === ids[0]);
    const pair = at > 0 ? [layers[at - 1].id, layers[at].id] : [];
    return pair.length && pair.every((i) => shown.has(i)) && shown.get(pair[0]) === shown.get(pair[1]) ? pair : [];
  }
  const found = [...shown.keys()].filter((i) => ids.includes(i));
  const taken = found.every((i) => shown.get(i)) ? found : found.filter((i) => !shown.get(i));
  return taken.length > 1 ? taken : [];
}

/** The layers of the artwork that show, bottom first: what Merge visible (two or more) and Stamp visible (any) take. */
export const showingArtwork = (layers: Layer[]): string[] => [...showing(layers)].filter(([, target]) => !target).map(([id]) => id);
