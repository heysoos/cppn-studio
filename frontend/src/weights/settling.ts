// After an edit to a group its new numbers are sampled in the page until the engine's own arrive,
// however long its render takes: weights asked for since the engine has made the edit.
import type { WeightGroup } from "../protocol";

/** `seq`: the edit's number, as the engine acknowledges it. */
export type Settling = { layer: string; groups: WeightGroup[]; seq: number };

/** `asked`: the render key the shown weights were asked for with; `key`: the layer's newest. */
export const settled = (s: Settling, now: { layer: string; ack: number; asked: string | undefined; key: string | undefined }): boolean =>
  now.layer !== s.layer || (now.ack >= s.seq && now.asked === now.key);
