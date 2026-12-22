// Moving, turning and scaling the selected layers together, groups among them. A group has no placement that places
// anything: its members move, with the image masks of the groups when those are linked, and each group's `transform`
// goes along for its effects. The engine stores the numbers worked out here (place_layers), so it cannot disagree.
import { isGroup, orderOf } from "./tree";
import { placeGroup, type GroupMove } from "../multi";
import type { Command, Doc, Transform } from "../protocol";

export type Start = { id: string; transform: Transform };
/** What a move takes hold of, and where it all began. `ids`: the layers it was asked for, groups by themselves. */
export type Held = { ids: string[]; layers: Start[]; masks: Start[]; groups: boolean };

/** Take hold of the layers named, a group with all in it. */
export function takeHold(doc: Doc, ids: readonly string[]): Held {
  const order = orderOf(doc.layers);
  const roots = order.roots(ids);
  const all = roots.flatMap((r) => order.block(r));
  const masks = all.flatMap((l) => (isGroup(l) && l.mask?.linked && !l.mask.layer ? [{ id: l.id, transform: { ...l.mask.transform } }] : []));
  return { ids: roots.map((l) => l.id), layers: all.map((l) => ({ id: l.id, transform: { ...l.transform } })), masks, groups: all.some(isGroup) };
}

function placeAll(held: Held, layers: { id: string; transform: Partial<Transform> }[], masks: { id: string; transform: Partial<Transform> }[]): Command[] {
  if (!held.groups) return layers.map(({ id, transform }) => ({ op: "set_layer", id, props: { transform } }));
  const byId = (of: typeof layers) => Object.fromEntries(of.map(({ id, transform }) => [id, transform]));
  return [{ op: "place_layers", layers: byId(layers), ...(masks.length && { masks: byId(masks) }), ids: held.ids }];
}

/** The edits that put what is held where a move has it. */
export const placeHeld = (held: Held, how: GroupMove): Command[] => placeAll(held, placeGroup(held.layers, how), placeGroup(held.masks, how));

/** The edits that put it back where it began. */
export const putBack = (held: Held): Command[] => placeAll(held, held.layers, held.masks);
