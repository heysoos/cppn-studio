// The layer placement each of the engine's pictures was drawn under. A picture brings the affine only,
// and an affine does not say: a flip across is also a half turn and a flip down, a flip both ways also
// a half turn, and an effect's angle follows the turn alone. The engine sends its state after every
// edit, before any picture drawn with it, so the placement in the last state is the picture's own.
import { fromAffine, invert, localAffine } from "../gl/affine";
import type { Affine, Doc, FrameHeader, Layer, Transform } from "../protocol";

let engineDoc: Doc | null = null;

/** The document as the engine last reported it (the page's own may be ahead, with edits still on their way). */
export function noteEngineDoc(doc: Doc): void {
  engineDoc = doc;
}

/** A layer as the engine last reported it. */
export function engineLayer(id: string): Layer | undefined {
  return engineDoc?.layers.find((l) => l.id === id);
}

/** The placement `toLocal` was made from: `known` when that is it, else the reading of it nearer to `known`. */
export function placementOf(toLocal: Affine, known?: Transform): Transform {
  if (known) {
    const own = localAffine(known);
    const size = Math.max(...toLocal.map(Math.abs));
    if (own.every((v, i) => Math.abs(v - toLocal[i]) <= 1e-9 * size)) return known;
  }
  const t = fromAffine(invert(toLocal)); // scale_x above 0
  return known && known.scale_x < 0 ? { ...t, rotation: t.rotation + Math.PI, scale_x: -t.scale_x, scale_y: -t.scale_y } : t;
}

/** The placement a picture that has just arrived was drawn under (undefined for a mask's, or a layer the engine has not reported). */
export function arrivedUnder(header: FrameHeader): Transform | undefined {
  if (header.kind === "mask") return undefined;
  const layer = engineDoc?.layers.find((l) => l.id === header.layer);
  if (layer?.kind === "group") return undefined; // its picture is placed on the canvas: only its effects have a placement, the one it has now
  const known = layer?.transform;
  return header.toLocal ? placementOf(header.toLocal, known) : known;
}
