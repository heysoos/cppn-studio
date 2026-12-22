// Which layers Merge, Merge visible and Stamp visible take: the twin of app/merge.py, so that the menu
// greys out what the engine would refuse.
import type { Layer } from "../protocol";
import { clipUnits, groupOf, isGroup, orderOf } from "./tree";

/** The layers that show, bottom first: id -> whether it is part of the target rather than of the
 * artwork. What is clipped to a hidden layer is hidden too, and belongs where that layer does; what is in a
 * hidden group is hidden, and in a group of the target part of it. `withGroups`: the groups that show something too. */
function showing(layers: Layer[], withGroups = false): Map<string, boolean> {
  const order = orderOf(layers);
  const out = new Map<string, boolean>();
  const look = (group: string, aimed: boolean) => {
    for (const { base, clipped } of clipUnits(order.of(group))) {
      if (!base.visible) continue;
      const target = aimed || base.target;
      for (const l of [base, ...clipped]) {
        if (!l.visible) continue;
        if (!isGroup(l)) {
          out.set(l.id, target);
          continue;
        }
        look(l.id, target);
        const inside = order.flat(l.id).flatMap((m) => (out.has(m.id) ? [out.get(m.id)!] : []));
        if (withGroups && inside.length) out.set(l.id, inside.includes(target) ? target : true);
      }
    }
  };
  look("", false);
  return out;
}

/** The layers that merging `ids` takes, bottom first, a group standing for all it holds; none when there is nothing to
 * merge. One layer merges into the one below it, a group by itself becomes one layer. Hidden layers stay, and so do
 * targets picked along with artwork. */
export function toMerge(layers: Layer[], ids: string[]): string[] {
  const order = orderOf(layers);
  const shown = showing(layers, true);
  const roots = order.roots(ids);
  if (roots.length === 1) {
    const [one] = roots;
    if (isGroup(one)) return shown.has(one.id) ? [one.id] : [];
    const siblings = order.of(groupOf(one));
    const at = siblings.indexOf(one);
    const pair = at > 0 ? [siblings[at - 1].id, one.id] : [];
    return pair.length && pair.every((i) => shown.has(i)) && shown.get(pair[0]) === shown.get(pair[1]) ? pair : [];
  }
  const found = roots.map((l) => l.id).filter((i) => shown.has(i));
  const taken = found.every((i) => shown.get(i)) ? found : found.filter((i) => !shown.get(i));
  return taken.length > 1 || (taken.length === 1 && isGroup(order.byId.get(taken[0]))) ? taken : [];
}

/** Every layer that is gone once `taken` (toMerge, or showingArtwork: `visible`) are merged into one, or was one of them: what
 * groups hold, hidden or not, and the groups left with nothing. A target in a merged group of the artwork stays. The
 * twin of `stacked`. */
export function mergedAway(layers: Layer[], taken: string[], visible = false): string[] {
  const order = orderOf(layers);
  const merged = taken.map((id) => order.byId.get(id)!);
  if (!merged.length) return [];
  const gone = new Set(merged.flatMap((l) => order.block(l)));
  if (!showing(layers, true).get(merged[0].id)) for (const l of merged.flatMap((m) => order.flat(m.id))) if (l.target) for (const m of order.block(l)) gone.delete(m);
  const top = merged[merged.length - 1];
  const around = new Set<Layer>(visible ? [] : order.above(top));
  for (const l of order.flat()) {
    // the inner ones of nested groups come first
    const inside = order.of(l.id);
    if (inside.length && !around.has(l) && inside.every((m) => gone.has(m))) gone.add(l);
  }
  return layers.filter((l) => gone.has(l)).map((l) => l.id);
}

/** The layers of the artwork that show, bottom first: what Merge visible (two or more) and Stamp visible (any) take. */
export const showingArtwork = (layers: Layer[]): string[] => [...showing(layers)].filter(([, target]) => !target).map(([id]) => id);
