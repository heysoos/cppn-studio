// A meter's typed field (click the number, or Enter on the meter). Kept apart to be tested.

/** The value a typed field commits, in the meter's own units; null when the entry is unchanged from
 * what the field opened with, so a field left open while the value changed elsewhere (the transform
 * box, the canvas) never writes its old number back; null too for an empty or unreadable entry. */
export function typedValue(typed: string, opened: string, displayScale: number): number | null {
  if (typed.trim() === opened.trim()) return null;
  const v = Number(typed.replace(/[^\d.eE+-]/g, ""));
  return typed.trim() !== "" && /\d/.test(typed) && Number.isFinite(v) ? v / displayScale : null;
}

/** Enter on a focused meter opens its field, except while the transform box is open: that Enter
 * applies the box. */
export const enterOpensTyping = (state: { transforming: boolean }) => !state.transforming;
