// After a merge, or its undo, one layer has another picture and the layers beside it have come or gone, all
// at once. The canvas goes on showing what it did until it has the pictures for the new document: drawn at
// once it would flash a single layer's old picture.
import type { Doc } from "../protocol";
import { imageOf } from "../gl/affine";
import type { ShownDoc } from "../layers/stack";
import { isGroup } from "../layers/tree";
import { showing, type Cached } from "./scheduler";

/** The longest the canvas waits for the new pictures. */
export const HOLD_MS = 2000;

/** Whether layers were swapped for one that keeps the id of one of them, or back. */
export function swapped(before: Doc, after: Doc): boolean {
  if (before.layers.length === after.layers.length) return false;
  const old = new Map(before.layers.map((l) => [l.id, l]));
  return after.layers.some((l) => {
    const was = old.get(l.id);
    return !!was && was !== l && imageOf(was) !== imageOf(l);
  });
}

/** Whether every picture and mask the canvas draws `doc` from is here, as the document now is. */
export function allHere(doc: ShownDoc, keys: Record<string, string>, maskKeys: Record<string, string | null>, cached: { layers: Map<string, Cached>; masks: Map<string, Cached> }): boolean {
  return showing(doc).every((l) => l.opacity <= 0 || ((isGroup(l) || cached.layers.get(l.id)?.key === keys[l.id]) && (!l.mask || cached.masks.get(l.id)?.key === maskKeys[l.id])));
}
