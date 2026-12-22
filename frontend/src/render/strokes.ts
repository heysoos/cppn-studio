// Strokes (fills, clears) the engine has been sent and has not drawn yet. The canvas puts each on the
// raster it has of the layer (Compositor.mark) and goes on from that: whatever is done with the layer
// before the engine's picture is here (moved, copied, flipped, picked, painted again) is done with the
// stroke on it. The raster is then ahead of the engine, and what follows keeps track of that.

/** What a raster ahead of the engine's pictures carries; a raster from the engine has none of it. */
export type Marked<R> = {
  /** The command of the last stroke on it: the engine's pictures from before that lack the stroke. */
  seq?: number;
  /** The key of the picture it stands in for, once the engine has said. */
  stands?: string;
  /** The raster as it was before that stroke: shown again if the stroke is undone or refused. */
  base?: R;
};

/** How many steps back are kept: strokes made faster than they are drawn would otherwise pile up on the card. */
export const KEPT_BACK = 3;

export function ahead(raster: { seq?: number } | undefined): boolean {
  return raster?.seq !== undefined;
}

/** A raster with no more than `depth` others under it. */
export function trimmed<R extends Marked<R>>(raster: R, depth = KEPT_BACK - 1): R {
  if (!raster.base) return raster;
  return { ...raster, base: depth > 0 ? trimmed(raster.base, depth - 1) : undefined };
}

/**
 * Whether a picture from the engine may take the place of a raster ahead by command `seq`: it holds every
 * stroke when the engine has answered the last one and the picture is the one the document now calls for.
 */
export function holdsAll(seq: number | undefined, key: string | undefined, lastAck: number, currentKey: string | null | undefined): boolean {
  return seq === undefined || (lastAck >= seq && key !== undefined && key === currentKey);
}

/**
 * The raster to go on with now that the engine has answered up to `lastAck` and the document calls for
 * the picture `key`: the one before a stroke that was undone or refused, or none (null) when there was
 * none and none is called for (the first stroke on a mask, undone).
 */
export function answered<R extends Marked<R> & { key: string }>(raster: R, lastAck: number, key: string | null | undefined): R | null {
  if (raster.seq === undefined || lastAck < raster.seq || (key != null && raster.stands === key)) return raster;
  if (key == null) return null;
  for (let under = raster.base; under; under = under.base) if (under.stands === key || (under.seq === undefined && under.key === key)) return under;
  return raster.stands === undefined ? { ...raster, stands: key } : raster;
}
