// What of the last frame still stands. A frame is the layers' clipping groups drawn in turn, each
// over what came before; where the first groups are drawn exactly as last time, their composite is
// kept and the frame starts from it, so a stroke or a drag draws only its own layer and up.
import type { Layer } from "../protocol";

/** Everything a group is drawn from: compared entry by entry, with ===. */
export type Signature = readonly unknown[];

const looks = new WeakMap<Layer, string>();

/** What the canvas draws a layer with, besides its pictures. The engine's replies bring every
 *  layer anew, so layers are compared by this and not by identity. */
export function lookOf(layer: Layer): string {
  let look = looks.get(layer);
  if (look === undefined) {
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const { net, z, train, trained_steps, name, folded, ...rest } = layer as Layer & Record<string, unknown>;
    looks.set(layer, (look = JSON.stringify(rest)));
  }
  return look;
}

export function same(a: Signature | undefined, b: Signature | undefined): boolean {
  return !!a && !!b && a.length === b.length && a.every((v, i) => v === b[i]);
}

/** How many of the first groups are the same in both. */
export function sharedGroups(a: readonly Signature[], b: readonly Signature[]): number {
  let n = 0;
  while (n < a.length && n < b.length && same(a[n], b[n])) n++;
  return n;
}

/**
 * Where a frame starts and what it leaves for the next: `from` groups are taken from the kept
 * composite, and the composite of the first `keep` groups is kept once drawn (0: leave what is
 * kept). What is worth keeping is what did not change since the last frame: it is likely not to
 * change in the next.
 */
export function planFrame(groups: readonly Signature[], last: readonly Signature[], kept: readonly Signature[]): { from: number; keep: number } {
  const from = kept.length && sharedGroups(kept, groups) === kept.length ? kept.length : 0;
  const still = sharedGroups(last, groups);
  return { from, keep: still < groups.length && still > from ? still : 0 };
}
