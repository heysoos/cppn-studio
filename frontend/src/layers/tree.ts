// Groups of layers: the order of the document's list, and what a group holds. The twin of the engine's
// document/groups.py. The list is flat, bottom first; a group is a layer whose members lie directly below it in one
// unbroken run, each with `group` set to its id. Whatever changes the order reads the list as a tree (Order) and
// writes it back from the tree, so a run cannot come out broken.
import type { Doc, GroupLayer, Layer } from "../protocol";

export const PASS_THROUGH = "pass_through";
/** Groups in groups. */
export const MAX_NESTING = 10;

export const isGroup = (layer: Layer | null | undefined): layer is GroupLayer => layer?.kind === "group";
export const anyGroups = (layers: readonly Layer[]): boolean => layers.some(isGroup);
/** The id of the group a layer is in; "" when in none. */
export const groupOf = (layer: Layer): string => layer.group ?? "";

/** A layer with those above it that are clipped to it, bottom first. */
export type ClipUnit = { base: Layer; clipped: Layer[] };

/** The clipping units of `siblings`, layers of one group. */
export function clipUnits(siblings: readonly Layer[]): ClipUnit[] {
  const out: ClipUnit[] = [];
  let i = 0;
  while (i < siblings.length) {
    let j = i + 1;
    while (j < siblings.length && siblings[j].clip) j++;
    out.push({ base: siblings[i], clipped: siblings.slice(i + 1, j) }); // a clipped layer with nothing below is its own base
    i = j;
  }
  return out;
}

/** The layers as a tree: `kids` holds each group's own members (and, under "", the top level), bottom first. */
export class Order {
  readonly kids = new Map<string, Layer[]>([["", []]]);
  readonly byId = new Map<string, Layer>();

  constructor(layers: readonly Layer[]) {
    for (const l of layers) {
      const at = this.kids.get(groupOf(l));
      if (at) at.push(l);
      else this.kids.set(groupOf(l), [l]);
      this.byId.set(l.id, l);
      if (isGroup(l) && !this.kids.has(l.id)) this.kids.set(l.id, []);
    }
  }

  /** The members of a group, without those of the groups in it. */
  of(group: string): Layer[] {
    return this.kids.get(group) ?? [];
  }

  /** The layers in a group, those of the groups in it too, as they lie in the document's list. */
  flat(group = ""): Layer[] {
    return this.of(group).flatMap((l) => this.block(l));
  }

  /** A layer and, for a group, everything in it: what moves, is copied and is deleted together. */
  block(layer: Layer): Layer[] {
    return isGroup(layer) ? [...this.flat(layer.id), layer] : [layer];
  }

  /** The groups a layer is in, innermost first. */
  above(layer: Layer): GroupLayer[] {
    const out: GroupLayer[] = [];
    for (let at = this.byId.get(groupOf(layer)); isGroup(at); at = this.byId.get(groupOf(at))) out.push(at);
    return out;
  }

  units(): ClipUnit[] {
    return [...this.kids.values()].flatMap(clipUnits);
  }

  /** The clipping unit a layer is in. */
  unitOf(layer: Layer): ClipUnit {
    return clipUnits(this.of(groupOf(layer))).find((u) => u.base === layer || u.clipped.includes(layer))!;
  }

  /** The layers named, bottom first, without those that lie in a group that is named too. */
  roots(ids: Iterable<string>): Layer[] {
    const named = new Set(ids);
    return this.flat().filter((l) => named.has(l.id) && !this.above(l).some((g) => named.has(g.id)));
  }

  /** How many levels of groups a layer is, itself counted. */
  height(layer: Layer): number {
    return isGroup(layer) ? 1 + Math.max(0, ...this.of(layer.id).map((l) => this.height(l))) : 0;
  }

  // Changing the tree: for an Order made by `edited`, whose layers are its own.

  /** Take a layer out of its place; what a group holds stays in it. */
  take(layer: Layer): void {
    this.kids.set(groupOf(layer), this.of(groupOf(layer)).filter((l) => l !== layer));
  }

  /** Put layers in a group, from place `at` among its members on (undefined: on top). */
  put(layers: Layer[], group = "", at?: number): void {
    const siblings = this.kids.get(group) ?? [];
    for (const l of layers) {
      if (group) l.group = group;
      else delete l.group;
      this.byId.set(l.id, l);
      if (isGroup(l) && !this.kids.has(l.id)) this.kids.set(l.id, []);
    }
    siblings.splice(at ?? siblings.length, 0, ...layers);
    this.kids.set(group, siblings);
  }

  /** Take layers out so that one thing can go in their place: the place among `group`'s members right above `after`,
   *  and the layers that were clipped to one taken out, now out of any place too (see clear_out in groups.py). */
  clearOut(taken: Layer[], group: string, after: Layer): { at: number; orphans: Layer[] } {
    const ids = new Set(taken.map((l) => l.id));
    const siblings = this.of(group);
    const lower = new Set(siblings.slice(0, siblings.indexOf(after) + 1));
    let orphans = this.units().filter((u) => ids.has(u.base.id)).flatMap((u) => u.clipped.filter((l) => !ids.has(l.id)));
    const around = new Set(group ? [group, ...this.above(this.byId.get(group)!).map((g) => g.id)] : []);
    for (const l of orphans) if (around.has(l.id)) l.clip = false;
    orphans = orphans.filter((l) => !around.has(l.id));
    for (const l of [...taken, ...orphans]) this.take(l);
    return { at: this.of(group).filter((l) => lower.has(l)).length, orphans };
  }
}

const orders = new WeakMap<readonly Layer[], Order>();
/** The tree of a document's layers, made once for each list of them. Not to be changed. */
export function orderOf(layers: readonly Layer[]): Order {
  let order = orders.get(layers);
  if (!order) orders.set(layers, (order = new Order(layers)));
  return order;
}

/** A tree over copies of the layers, to change and write back. */
const edited = (doc: Doc): Order => new Order(doc.layers.map((l) => ({ ...l })));

/** The document in the order of an edited tree. A layer nothing happened to is the very one it was: what is kept for it stays good. */
function written(doc: Doc, order: Order): Doc {
  const was = new Map(doc.layers.map((l) => [l.id, l as unknown as Record<string, unknown>]));
  const same = (l: Layer): Layer => {
    const [old, now] = [was.get(l.id), l as unknown as Record<string, unknown>];
    return old && Object.keys(old).length === Object.keys(now).length && Object.keys(old).every((k) => old[k] === now[k]) ? (old as unknown as Layer) : l;
  };
  return { ...doc, layers: order.flat().map(same) };
}

/** Where layers go: right above or below another, in the group that one is in, or on top in `group` ("": out of every group). */
export type Slot = { above?: string | null; below?: string | null; group?: string };

function placeOf(order: Order, { above, below, group }: Slot): { group: string; at: number | undefined } | null {
  if (above && below) return null;
  if (group && !isGroup(order.byId.get(group))) return null;
  const beside = above || below;
  if (!beside) return { group: group ?? "", at: undefined };
  const layer = order.byId.get(beside);
  if (!layer || (group !== undefined && groupOf(layer) !== group)) return null;
  return { group: groupOf(layer), at: order.of(groupOf(layer)).indexOf(layer) + (above ? 1 : 0) };
}

/** Add layers at a slot. `members`: what the groups among them hold, bottom first, their `group` set. */
export function insert(doc: Doc, layers: Layer[], slot: Slot, members: Layer[] = []): Doc {
  const order = edited(doc);
  const place = placeOf(order, slot);
  if (!place) return doc;
  for (const m of members) {
    const at = order.kids.get(groupOf(m));
    if (at) at.push(m);
    else order.kids.set(groupOf(m), [m]);
    order.byId.set(m.id, m);
  }
  order.put(layers, place.group, place.at);
  return written(doc, order);
}

/** Move layers (a group with all in it), keeping their order, to a slot; the same document when they cannot go there. */
export function move(doc: Doc, ids: readonly string[], slot: Slot): Doc {
  const order = edited(doc);
  const moved = order.roots(ids);
  const taken = new Set(moved.flatMap((m) => order.block(m)).map((l) => l.id));
  if (!moved.length || [slot.above, slot.below, slot.group].some((i) => !!i && taken.has(i))) return doc;
  for (const l of moved) order.take(l);
  const place = placeOf(order, slot);
  if (!place) return doc;
  const depth = place.group ? order.above(order.byId.get(place.group)!).length + 1 : 0;
  if (moved.some((l) => depth + order.height(l) > MAX_NESTING)) return doc;
  order.put(moved, place.group, place.at);
  return written(doc, order);
}

/** Move a layer (a group with all in it) to `index` in the list. Where that leaves a choice of group, it stays in the
 *  one it is in, or else goes in as few as it can. */
export function moveTo(doc: Doc, id: string, index: number): Doc {
  const order = edited(doc);
  const layer = order.byId.get(id);
  if (!layer) return doc;
  const first = index - order.block(layer).length + 1;
  if (first < 0 || index >= doc.layers.length) return doc;
  order.take(layer);
  const rest = order.flat();
  const choices = [""];
  const over = rest[first];
  if (over) {
    choices[0] = isGroup(over) ? over.id : groupOf(over);
    for (let g = choices[0]; g && order.block(order.byId.get(g)!)[0] === over; ) choices.push((g = groupOf(order.byId.get(g)!)));
  }
  const where = choices.includes(groupOf(layer)) ? groupOf(layer) : choices[choices.length - 1];
  const before = new Set(rest.slice(0, first));
  order.put([layer], where, order.of(where).filter((l) => before.has(l)).length);
  return written(doc, order);
}

/** Take a layer (a group with all in it) out. */
export function remove(doc: Doc, id: string): Doc {
  const order = orderOf(doc.layers);
  const layer = order.byId.get(id);
  if (!layer) return doc;
  const gone = new Set(order.block(layer));
  return { ...doc, layers: doc.layers.filter((l) => !gone.has(l)) };
}

/** Put layers in `made`, a new group, at the topmost one's place (_op_group in app/groups.py). None: an empty group at `slot`. */
export function groupLayers(doc: Doc, ids: readonly string[], made: GroupLayer, slot: Slot): Doc {
  const order = edited(doc);
  const picked = order.roots(ids);
  if (!picked.length) return insert(doc, [made], slot);
  const named = new Set(picked.map((l) => l.id));
  const top = picked[picked.length - 1];
  const parent = groupOf(top);
  if ((parent ? order.above(top).length : 0) + 1 + Math.max(...picked.map((l) => order.height(l))) > MAX_NESTING) return doc;
  const { base, clipped } = order.unitOf(top);
  const over = new Set(clipped.map((c) => c.id));
  // Layers that are all clipped to one that stays out: the group is clipped to it in their place.
  const group: GroupLayer = { ...made, clip: picked.every((l) => over.has(l.id)) && !named.has(base.id) };
  const bases = new Map(order.units().flatMap((u) => u.clipped.map((c) => [c.id, u.base.id] as const)));
  const { at, orphans } = order.clearOut(picked, parent, group.clip ? top : [base, ...clipped][clipped.length]);
  for (const l of picked) if (!named.has(bases.get(l.id) ?? l.id)) l.clip = false; // its base is not in the group: it would be clipped to another
  order.put([group, ...orphans], parent, at);
  order.put(picked, group.id);
  return written(doc, order);
}

/** What a group holds goes in its place, still hidden, in the target or clipped when the group was. */
export function ungroup(doc: Doc, id: string): Doc {
  const order = edited(doc);
  const group = order.byId.get(id);
  if (!isGroup(group)) return doc;
  const inside = [...order.of(id)];
  const at = order.of(groupOf(group)).indexOf(group);
  const clipped = group.clip && at > 0;
  inside.forEach((l, n) => {
    l.clip = clipped || (l.clip && n > 0);
    l.target = l.target || group.target;
    l.visible = l.visible && group.visible;
  });
  order.take(group);
  order.put(inside, groupOf(group), at);
  return written(doc, order);
}

/** Whether a layer is the bottom one of its group, or of the document: it has nothing to be clipped to. */
export const isLowest = (layers: readonly Layer[], layer: Layer): boolean => orderOf(layers).of(groupOf(layer))[0]?.id === layer.id;

/** What is wrong with the groups of a list of layers; null when nothing is. For tests, and for what the page makes itself. */
export function broken(layers: readonly Layer[]): string | null {
  const order = new Order(layers);
  for (const l of layers) {
    if (groupOf(l) && !isGroup(order.byId.get(groupOf(l)))) return `${l.id}: no group ${l.group}`;
    if (order.above(l).length + (isGroup(l) ? 1 : 0) > MAX_NESTING) return `${l.id}: nested too deep`;
  }
  const placed = order.flat();
  return placed.length === layers.length && placed.every((l, i) => l === layers[i]) ? null : "a group's layers are not in one run below it";
}

// ------------------------------------------------------------------- the look

/** Whether a group is composited by itself, as one picture, before it blends. `clipped`: whether any layer is clipped
 *  to it. One that is clipped itself always is. */
export function isolated(group: GroupLayer, clipped: boolean): boolean {
  return group.blend !== PASS_THROUGH || needsOne(group, clipped);
}

const needsOne = (group: GroupLayer, clipped: boolean): boolean => clipped || (group.effects_on && group.effects.some((e) => e.enabled));

/** Whether a group must be one picture whatever its blend mode: Pass through then means Normal. */
export function mustIsolate(layers: readonly Layer[], group: GroupLayer): boolean {
  const { base, clipped } = orderOf(layers).unitOf(group);
  return base !== group || needsOne(group, clipped.length > 0);
}

/** The mode a layer or an isolated group blends in. */
export const blendOf = (layer: Layer): string => (layer.blend === PASS_THROUGH ? "normal" : layer.blend);

/** The mode the panel shows for a layer: Pass through reads as Normal while the group must be one picture. */
export const shownBlend = (layers: readonly Layer[], layer: Layer): string => (layer.blend === PASS_THROUGH && isGroup(layer) && mustIsolate(layers, layer) ? "normal" : layer.blend);

/** Whether a layer is drawn as part of the training target: what is clipped to a layer belongs where that layer does, and
 *  all a group holds where the group does. */
export function inTarget(order: Order, layer: Layer): boolean {
  return [layer, ...order.above(layer)].some((l) => order.unitOf(l).base.target);
}

/** What a group holds, to be shown by itself: layers of the target are left out, unless the group is part of it. */
export function held(order: Order, group: GroupLayer): Layer[] {
  if (inTarget(order, group)) return order.flat(group.id).map((l) => ({ ...l, target: false }));
  const inside = (id: string): Layer[] =>
    clipUnits(order.of(id))
      .filter((u) => !u.base.target)
      .flatMap((u) => [u.base, ...u.clipped].flatMap((l) => (isGroup(l) ? [...inside(l.id), l] : [l])));
  return inside(group.id).map((l) => (l.target ? { ...l, target: false } : l));
}

/** The layers of the groups' own rows in the Layers panel that show: those in no folded group. */
export function unfolded(layers: readonly Layer[]): Layer[] {
  const order = orderOf(layers);
  return layers.filter((l) => !order.above(l).some((g) => g.folded));
}

/** The ids of the groups a layer is in, innermost first. */
export const groupsAround = (layers: readonly Layer[], id: string): string[] => {
  const order = orderOf(layers);
  const layer = order.byId.get(id);
  return layer ? order.above(layer).map((g) => g.id) : [];
};

/** The layers that layer `id` can aim at or read: not itself, nor the groups it is in, whose pictures hold it. */
export const othersThan = (layers: readonly Layer[], id: string): Layer[] => {
  const around = groupsAround(layers, id);
  return layers.filter((l) => l.id !== id && !around.includes(l.id));
};
