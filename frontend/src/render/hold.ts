// After a merge, or its undo, one layer has another picture and the layers beside it have come or gone, all
// at once, and their pictures take a while to come. Until then the canvas goes on drawing the layers from
// before in their place, from the pictures it has of them: it can be moved about, and every other layer
// changes as ever. The new pictures are kept aside and go on it together.
import type { Doc, Frame, Layer, Transform } from "../protocol";
import { imageOf } from "../gl/affine";
import { groupOf, isGroup } from "../layers/tree";
import type { Cached } from "./scheduler";
import { holdsAll } from "./strokes";

type Pictures = { layers: Map<string, Cached>; masks: Map<string, Cached> };
/** What the canvas draws from. */
export type Shown = { doc: Doc; solo: string[]; renderKeys: Record<string, string>; maskKeys: Record<string, string | null> };

/** Whether layers were swapped for one that keeps the id of one of them, or back. */
export function swapped(before: Doc, after: Doc): boolean {
  if (before.layers.length === after.layers.length) return false;
  const old = new Map(before.layers.map((l) => [l.id, l]));
  return after.layers.some((l) => {
    const was = old.get(l.id);
    return !!was && was !== l && imageOf(was) !== imageOf(l);
  });
}

/** The layers of `a` that `b` has not, or has with another image. */
function apart(a: Doc, b: Doc): string[] {
  const other = new Map(b.layers.map((l) => [l.id, l]));
  return a.layers.filter((l) => !other.has(l.id) || imageOf(other.get(l.id)!) !== imageOf(l)).map((l) => l.id);
}

const only = <T>(of: Record<string, T>, ids: string[]): Record<string, T> => Object.fromEntries(ids.filter((id) => id in of).map((id) => [id, of[id]]));

export class Hold {
  /** The document as the canvas draws it: the layers from before where the new ones will be, the others as they now are. */
  doc: Doc;
  /** The layers drawn in place of the new ones, bottom first. */
  readonly was: string[];
  /** The layers whose pictures are waited for. */
  readonly now: Set<string>;
  private readonly before: Shown;
  private readonly soloAfter: string[];
  private readonly frames = { layer: new Map<string, Frame>(), mask: new Map<string, Frame>() };
  /** Pictures the engine could not draw: not waited for. */
  private readonly failed = new Set<string>();
  /** The last stroke on a new layer: pictures from before it are not taken. */
  private seq: number | undefined;
  private at: { tx: number; ty: number } | null = null;

  /** `merges`: the layers that went into each merge known of. */
  constructor(before: Shown, after: Shown, merges: string[][] = []) {
    this.before = before;
    const [was, now] = [apart(before.doc, after.doc), apart(after.doc, before.doc)];
    // a layer painted on in the meantime has another image too, but is no part of the swap
    const swap = [...was.filter((id) => !now.includes(id)), ...now.filter((id) => !was.includes(id))];
    const merge = swap.length ? [...merges].reverse().find((ids) => swap.every((id) => ids.includes(id))) : undefined;
    const part = (id: string) => !merge || merge.includes(id);
    this.was = was.filter(part);
    this.now = new Set(now.filter(part));
    this.soloAfter = after.solo;
    this.doc = before.doc;
    this.follow(after.doc);
  }

  /** The document changed. */
  follow(doc: Doc): void {
    const next = new Map(doc.layers.map((l) => [l.id, l]));
    // the one layer that comes: a merge's result, or, with a merge undone, the group that was merged
    const roots = doc.layers.filter((l) => this.now.has(l.id) && !this.now.has(groupOf(l)));
    const result = roots.length === 1 ? roots[0] : undefined;
    // a result that is moved takes what stands in for it along
    const { tx, ty } = result?.transform ?? this.at ?? { tx: 0, ty: 0 };
    const [dx, dy] = this.at ? [tx - this.at.tx, ty - this.at.ty] : [0, 0];
    this.at = result ? { tx, ty } : this.at;
    const by = <T extends { transform: Transform }>(it: T): T => ({ ...it, transform: { ...it.transform, tx: it.transform.tx + dx, ty: it.transform.ty + dy } });
    const move = (l: Layer): Layer => {
      if (dx || dy) l = isGroup(l) && l.mask?.linked && !l.mask.layer ? { ...by(l), mask: by(l.mask) } : by(l);
      const group = groupOf(l); // one it was in that is ungrouped meanwhile leaves it where the result now is
      return !group || this.was.includes(group) || next.has(group) ? l : { ...l, group: result && groupOf(result) };
    };
    const layers = this.doc.layers.flatMap((l) => (this.was.includes(l.id) ? [move(l)] : next.has(l.id) ? [next.get(l.id)!] : []));
    doc.layers.forEach((l, i) => {
      if (this.now.has(l.id) || layers.some((o) => o.id === l.id)) return;
      const below = doc.layers[i - 1]?.id; // a layer made meanwhile
      const at = this.now.has(below) ? layers.reduce((top, o, n) => (this.was.includes(o.id) ? n : top), -1) : layers.findIndex((o) => o.id === below);
      layers.splice(at + 1, 0, l);
    });
    this.doc = { ...doc, layers };
  }

  shown(state: Shown): Shown {
    return {
      doc: this.doc,
      solo: state.solo === this.soloAfter ? this.before.solo : state.solo.flatMap((id) => (this.now.has(id) ? this.was : [id])),
      renderKeys: { ...state.renderKeys, ...only(this.before.renderKeys, this.was) },
      maskKeys: { ...state.maskKeys, ...only(this.before.maskKeys, this.was) },
    };
  }

  /** The layer a stroke on `id` shows on: the topmost of those standing in for it. */
  standIn(id: string): string {
    return this.now.has(id) ? (this.doc.layers.filter((l) => this.was.includes(l.id) && l.visible && !isGroup(l)).at(-1)?.id ?? id) : id;
  }

  /** A stroke was sent for a new layer. */
  struck(seq: number): void {
    this.seq = seq;
    this.frames.layer.clear();
    this.frames.mask.clear();
  }

  /** The command a picture of a new layer has to be newer than, if any. */
  ahead(): number | undefined {
    return this.seq;
  }

  /** Keep a picture of a new layer aside. */
  take(kind: "layer" | "mask", frame: Frame, lastAck: number, key: string | null | undefined): void {
    if (frame.header.final && holdsAll(this.seq, frame.header.key, lastAck, key)) this.frames[kind].set(frame.header.layer!, frame);
  }

  fail(kind: "layer" | "mask", id: string): void {
    this.failed.add(`${kind}:${id}`);
  }

  /** The pictures there will be once the hold is over: those of the canvas, with the ones kept aside. */
  cached(cached: Pictures): Pictures {
    const pick = (kind: "layer" | "mask", have: Map<string, Cached>) => {
      const out = new Map([...have].filter(([id]) => !this.was.includes(id) && !this.now.has(id)));
      for (const [id, { header }] of this.frames[kind]) if (header.region) out.set(id, { key: header.key!, region: header.region });
      return out;
    };
    return { layers: pick("layer", cached.layers), masks: pick("mask", cached.masks) };
  }

  /** Whether nothing more is waited for. `missing`: what the view still needs, given these pictures and
   * keys. A layer in training is always behind the document: any picture of it since the swap will do. */
  over(state: Shown, missing: (keys: Pick<Shown, "renderKeys" | "maskKeys">) => { layers: string[]; masks: string[] }): boolean {
    const own = (kind: "layer" | "mask") => Object.fromEntries([...this.frames[kind]].map(([id, f]) => [id, f.header.key!]));
    const { layers, masks } = missing({ renderKeys: { ...state.renderKeys, ...own("layer") }, maskKeys: { ...state.maskKeys, ...own("mask") } });
    const waits = (kind: "layer" | "mask") => (id: string) => this.now.has(id) && !this.failed.has(`${kind}:${id}`);
    return !layers.some(waits("layer")) && !masks.some(waits("mask"));
  }

  /** The pictures kept aside. */
  taken(): { layers: Frame[]; masks: Frame[] } {
    return { layers: [...this.frames.layer.values()], masks: [...this.frames.mask.values()] };
  }
}
