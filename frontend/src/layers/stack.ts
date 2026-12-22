// What the canvas draws, in the order it draws it: the twin of `_Stack` in the engine's composite/compositor.py.
// A Pass through group at full opacity without a mask is not there: its members lie in its place. No WebGL here.
import type { Doc, EffectSpec, Layer } from "../protocol";
import { layerReach } from "../effects/space";
import { anyGroups, clipUnits, groupOf, isGroup, isolated, Order, orderOf } from "./tree";

/** `layer`: drawn from its own picture. `group`: composited by itself, then drawn as one layer.
 *  `mixed`: its members drawn over the backdrop, which then goes part of the way to that. */
export type Node = { layer: Layer; how: "layer" | "group" | "mixed"; kids: Unit[]; /** Tells its picture from others of the same group. */ key: string };
/** A layer and what is clipped to it. `draws`: false when it is there only for its shape. `shape`: what the clipped are
 *  cut to, when that is not `base` as it is drawn. */
export type Unit = { base: Node; draws: boolean; clipped: Node[]; shape?: Node };

/** A document as the canvas shows it. `aims`: the layers of the whole document, when only its target is drawn. */
export type ShownDoc = Doc & { aims?: Layer[] };

const NONE: ReadonlySet<string> = new Set();

class Stack {
  private readonly drawn = new Set<string>();
  private readonly aimed = new Map<string, boolean>();
  private readonly passes = new Map<boolean, Stack>();

  /** `target`: draw the layers of the target (true), the others (false), or all (null). `held`: groups that are drawn
   *  as groups though nothing in the document says so: a stroke has begun a mask on them. */
  constructor(private readonly order: Order, private readonly target: boolean | null, private readonly held: ReadonlySet<string>, private readonly mark = "") {
    this.note("", false);
  }

  private note(group: string, aimed: boolean): boolean {
    let found = false;
    for (const { base, clipped } of clipUnits(this.order.of(group))) {
      const unit = aimed || base.target;
      for (const l of [base, ...clipped]) {
        this.aimed.set(l.id, unit);
        const any = isGroup(l) ? this.note(l.id, unit) || this.target === null : this.target === null || unit === this.target;
        if (!any) continue;
        this.drawn.add(l.id);
        found = true;
      }
    }
    return found;
  }

  /** The pass that draws all of a layer's own picture. */
  private own(layer: Layer): Stack {
    const aimed = this.aimed.get(layer.id)!;
    let pass = this.passes.get(aimed);
    if (!pass) this.passes.set(aimed, (pass = new Stack(this.order, aimed, this.held, "#")));
    return pass;
  }

  private isWhole(layer: Layer): boolean {
    if (this.target === null || !isGroup(layer)) return true;
    const own = this.own(layer);
    return this.order.flat(layer.id).every((l) => this.drawn.has(l.id) === own.drawn.has(l.id));
  }

  private node(layer: Layer, one: boolean): Node {
    if (!isGroup(layer)) return { layer, how: "layer", kids: [], key: layer.id };
    return { layer, how: one ? "group" : "mixed", kids: this.units(layer.id), key: layer.id + this.mark };
  }

  units(group: string): Unit[] {
    const out: Unit[] = [];
    for (const { base, clipped: all } of clipUnits(this.order.of(group))) {
      const one = isGroup(base) && isolated(base, all.length > 0);
      if (isGroup(base) && !one && base.visible && base.opacity >= 1 && !base.mask && !this.held.has(base.id)) {
        out.push(...this.units(base.id));
        continue;
      }
      const clipped = all.filter((l) => this.drawn.has(l.id));
      const draws = this.drawn.has(base.id);
      if (!draws && !clipped.length) continue;
      const shape = clipped.length > 0 && !this.isWhole(base) ? this.own(base).node(base, true) : undefined;
      out.push({ base: this.node(base, one), draws, clipped: clipped.map((l) => this.node(l, true)), ...(shape && { shape }) });
    }
    return out;
  }
}

const known = new WeakMap<Layer[], Map<string, Unit[]>>();

/** The units a document is drawn in, bottom first; worked out once for each list of layers. */
export function unitsOf(doc: ShownDoc, held: ReadonlySet<string> = NONE): Unit[] {
  const layers = doc.aims ?? doc.layers;
  const key = held.size ? [...held].sort().join() : "";
  let made = known.get(layers);
  if (!made) known.set(layers, (made = new Map()));
  const which = (doc.aims ? "target " : "") + key;
  let units = made.get(which);
  if (!units) made.set(which, (units = new Stack(orderOf(layers), doc.aims ? true : null, held).units("")));
  return units;
}

/** The layers of the target, or of the picture, with the groups that hold any; each group's run is unbroken. */
export function partOf(layers: Layer[], target: boolean): Layer[] {
  const order = orderOf(layers);
  const part = (group: string, aimed: boolean): Layer[] =>
    clipUnits(order.of(group)).flatMap(({ base, clipped }) => {
      const unit = aimed || base.target;
      return [base, ...clipped].flatMap((l) => {
        if (!isGroup(l)) return unit === target ? [l] : [];
        const inside = part(l.id, unit);
        return inside.length || unit === target ? [...inside, l] : [];
      });
    });
  return part("", false);
}

/** How far around the view (shares of the canvas's short side) each layer's picture, and its mask's, is read: a layer's as far
 *  as its effects reach, and all in a group as far as the group's own effects do on top. */
export type Reaches = { layer: Record<string, number>; mask: Record<string, number> };

const reaches = new WeakMap<Layer[], { catalogue: object; got: Reaches }>();
export function reachesOf(layers: Layer[], catalogue: Record<string, EffectSpec>): Reaches {
  const was = reaches.get(layers);
  if (was?.catalogue === catalogue) return was.got;
  const got: Reaches = { layer: {}, mask: {} };
  const groups = anyGroups(layers);
  for (let i = layers.length - 1; i >= 0; i--) {
    const l = layers[i]; // a group comes before its members
    const around = groups && l.group ? got.layer[groupOf(l)] ?? 0 : 0;
    got.mask[l.id] = around;
    got.layer[l.id] = around + layerReach(l, catalogue);
  }
  reaches.set(layers, { catalogue, got });
  return got;
}
