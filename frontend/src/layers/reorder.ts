// Dropping a dragged layer row on another, as in Photoshop: a line between rows shows where it lands.

export type Side = "above" | "below";

/** Which side of a row the pointer is on: its upper half drops above the row, its lower half below. */
export function dropSide(pointerY: number, rowTop: number, rowHeight: number): Side {
  return pointerY - rowTop < rowHeight / 2 ? "above" : "below";
}

/** The layer's new index (0 = bottom of the stack) when the layer at `from` is dropped on the
 * `side` of the row at `target`; null when it would stay where it is. */
export function dropIndex(from: number, target: number, side: Side): number | null {
  const slot = side === "above" ? target + 1 : target; // insertion point among all the layers
  const to = from < slot ? slot - 1 : slot; // once the layer is taken out
  return to === from ? null : to;
}
