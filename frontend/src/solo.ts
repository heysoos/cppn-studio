// Solo: the canvas shows only some layers, by themselves. Each layer row has a solo dot. It is a
// way of looking, not an edit: the document, what is exported and what is trained toward stay as
// they are.
import { clipUnits, held, isGroup, Order, orderOf } from "./layers/tree";
import type { Doc, Layer } from "./protocol";

/** Whether any soloed layer is still in the document. */
export function isSoloing(doc: Doc, solo: readonly string[]): boolean {
  return solo.length > 0 && doc.layers.some((layer) => solo.includes(layer.id));
}

/** What the canvas shows: only the soloed layers, each as it looks by itself. They are shown even
 * when hidden or a target; a clip stays only when the layer it clips to is soloed too. A group shows
 * what it holds; a layer in a group that is not soloed shows with the look of the groups around it. */
export function soloDoc(doc: Doc, solo: readonly string[]): Doc {
  if (!isSoloing(doc, solo)) return doc;
  const order = orderOf(doc.layers);
  const only = (group: string): Layer[] =>
    clipUnits(order.of(group)).flatMap(({ base, clipped }) => {
      const baseIn = solo.includes(base.id);
      return [base, ...clipped].flatMap((layer) => {
        const picked = solo.includes(layer.id);
        const inside = !isGroup(layer) ? [] : picked ? held(order, layer).map((l) => (solo.includes(l.id) ? { ...l, visible: true } : l)) : only(layer.id);
        if (!picked && !inside.length) return [];
        return [...inside, { ...layer, visible: true, target: false, clip: layer !== base && baseIn && layer.clip }];
      });
    });
  return { ...doc, layers: only("") };
}

/** Add a layer to the solo, or take it away. */
export function toggleSolo(current: readonly string[], id: string): string[] {
  return current.includes(id) ? current.filter((each) => each !== id) : [...current, id];
}

/** Whether a solo shows any of a layer: itself, a group it is in, or, for a group, something in it. */
export function soloShows(layers: readonly Layer[], solo: readonly string[], layer: Layer): boolean {
  const order = orderOf(layers);
  return [...order.block(layer), ...order.above(layer)].some((l) => solo.includes(l.id));
}

/** What an effect's eyedropper reads: its layer by itself, plain (full opacity, no mask or blend),
 *  with that effect and every one after it switched off, so the colour picked is the one it sees. */
export function beforeEffect(doc: Doc, at: { layer: string; effect: string }): Doc {
  const order = new Order(doc.layers);
  const layer = order.byId.get(at.layer);
  if (!layer) return doc;
  const from = layer.effects.findIndex((e) => e.id === at.effect);
  const effects = layer.effects.map((e, i) => (from >= 0 && i >= from ? { ...e, enabled: false } : e));
  const { group: _, ...alone } = layer;
  return { ...doc, layers: [...(isGroup(layer) ? held(order, layer) : []), { ...alone, effects, visible: true, target: false, clip: false, opacity: 1, blend: "normal", mask: null } as Layer] };
}
