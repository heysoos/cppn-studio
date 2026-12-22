// Where rows dragged in the Layers panel land, as in Photoshop: onto a group puts them in it, a line between rows
// shows the place, and its indent which group that is in. No DOM here.
import type { Doc, Layer } from "../protocol";
import { groupOf, isGroup, move, Order, orderOf, type Slot } from "./tree";

export type Landing = {
  slot: Slot;
  /** The group it lands in, whose folder lights up. */
  lands: string | null;
  /** Onto this group's row; else a line under or over a row, `depth` levels in. */
  into?: string;
  line?: { row: string; side: "top" | "bottom"; depth: number };
};

/** Pulling the pointer this far left takes a drop at the end of a group out of it, a level at a time. */
export const PULL_PX = 18;

const placeOf = (layers: Layer[]): string => layers.map((l) => `${l.id}<${groupOf(l)}`).join();

/**
 * Where `dragged` lands with the pointer over the row of the layer `over`, `at` of the way down it (0 to 1; past 1
 * below the last row), and `pulled` pixels left of where the drag began. Null when they cannot go there, or are there.
 */
export function landing(doc: Doc, dragged: readonly string[], over: string, at: number, pulled: number): Landing | null {
  const order = orderOf(doc.layers);
  const row = order.byId.get(over);
  if (!row) return null;
  const moved = new Set(order.roots(dragged));
  if ([row, ...order.above(row)].some((l) => moved.has(l))) return null; // onto themselves
  const parent = groupOf(row) || null;
  const depth = order.above(row).length;
  let land: Landing;
  if (isGroup(row) && at > 0.25 && at < 0.75) land = { slot: { group: row.id }, lands: row.id, into: row.id };
  else if (at < 0.5) land = { slot: { above: row.id }, lands: parent, line: { row: over, side: "top", depth } };
  else if (isGroup(row) && !row.folded && order.of(row.id).length) land = { slot: { group: row.id }, lands: row.id, line: { row: over, side: "bottom", depth: depth + 1 } };
  else {
    // under the last layer of a group: it stays in the group, and pulling left takes it out
    let last: Layer = row;
    for (let out = Math.round(pulled / PULL_PX); out > 0 && groupOf(last) && lowestLeft(order, last, moved); out--) last = order.byId.get(groupOf(last))!;
    land = { slot: { below: last.id }, lands: groupOf(last) || null, line: { row: over, side: "bottom", depth: order.above(last).length } };
  }
  const after = move(doc, dragged, land.slot);
  return after === doc || placeOf(after.layers) === placeOf(doc.layers) ? null : land;
}

/** Whether a layer is the lowest of its group once those dragged are taken out. */
const lowestLeft = (order: Order, layer: Layer, moved: ReadonlySet<Layer>): boolean => order.of(groupOf(layer)).find((l) => !moved.has(l)) === layer;
