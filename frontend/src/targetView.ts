// What the canvas shows: the picture (every layer not marked as target), the target (only those),
// or the target laid half-transparent over the picture, to arrange one against the other.
import { partOf, type ShownDoc } from "./layers/stack";
import { clipUnits, isGroup, Order } from "./layers/tree";
import type { Doc, Layer } from "./protocol";

export type TargetView = "picture" | "target" | "both";

/** The target at half strength: each clipping unit marked as target, once, wherever it lies. */
function halved(layers: Layer[]): Layer[] {
  const order = new Order(layers);
  const half = new Set<Layer>();
  const mark = (group: string): void => {
    for (const { base, clipped } of clipUnits(order.of(group)))
      for (const l of [base, ...clipped]) {
        if (base.target) half.add(l);
        else if (isGroup(l)) mark(l.id);
      }
  };
  mark("");
  return layers.map((l) => (half.has(l) ? { ...l, opacity: l.opacity * 0.5 } : l));
}

const made = new WeakMap<Doc, Partial<Record<TargetView, ShownDoc>>>();

/** A clipping unit belongs to the picture or the target as its base does, and all a group holds as the group does. */
export function shownDoc(doc: Doc, view: TargetView): ShownDoc {
  if (!doc.layers.some((layer) => layer.target)) return doc;
  let known = made.get(doc);
  if (!known) made.set(doc, (known = {}));
  return (known[view] ??=
    view === "both" ? { ...doc, layers: halved(doc.layers) } : view === "picture" ? { ...doc, layers: partOf(doc.layers, false) } : { ...doc, layers: partOf(doc.layers, true), aims: doc.layers });
}
