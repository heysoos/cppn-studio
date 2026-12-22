// Which text layers a click can land in: the ones the canvas shows (its Artwork / Both / Targets
// view and solo), topmost first. Being a training target decides which view shows a layer, never
// whether it is text.
import type { Doc, TextLayer } from "../protocol";
import { isSoloing, soloDoc } from "../solo";
import { shownDoc, type TargetView } from "../targetView";
import { orderOf } from "../layers/tree";
import { isText } from "./model";

export function clickableText(doc: Doc, view: TargetView, solo: readonly string[]): TextLayer[] {
  const shown = isSoloing(doc, solo) ? soloDoc(doc, solo) : shownDoc(doc, view);
  const order = orderOf(shown.layers);
  return shown.layers.filter((l): l is TextLayer => isText(l) && l.visible && order.above(l).every((g) => g.visible)).reverse();
}
