/** The largest box of this shape (width over height) inside `maxW` x `maxH`, in whole pixels and
 * never thinner than 4. */
export function fitBox(aspect: number, maxW: number, maxH: number): { w: number; h: number } {
  const w = Math.min(maxW, maxH * aspect);
  return { w: Math.max(4, Math.round(w)), h: Math.max(4, Math.min(maxH, Math.round(w / aspect))) };
}
