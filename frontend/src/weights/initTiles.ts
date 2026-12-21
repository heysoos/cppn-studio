// The starting-weights tiles last drawn, per layer: a return to the Weights section shows them at
// once instead of asking the engine again for the same pictures.
import type { RawPicture } from "../render/ownLook";

const kept = new Map<string, { key: string; tiles: Map<string, RawPicture> }>();

/** Keep one tile's picture, drawn for `key` (the layer's network, latent, canvas and the asked draws). */
export function rememberTile(layerId: string, key: string, name: string, picture: RawPicture): void {
  let entry = kept.get(layerId);
  if (!entry || entry.key !== key) kept.set(layerId, (entry = { key, tiles: new Map() }));
  entry.tiles.set(name, picture);
}

/** The tiles kept for this layer and key, or null. */
export function initTiles(layerId: string, key: string): Map<string, RawPicture> | null {
  const entry = kept.get(layerId);
  return entry && entry.key === key ? new Map(entry.tiles) : null;
}
