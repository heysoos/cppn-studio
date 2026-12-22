// Where a layer's mask can come from: nothing, an image, this layer's own picture, or another layer.
import type { Layer } from "../protocol";
import { groupsAround } from "./tree";

/** "" no mask, "image" an image, or the id of the layer the mask is read from. */
export function maskSource(layer: Layer): string {
  const mask = layer.mask;
  return !mask ? "" : mask.layer ? mask.layer : "image";
}

export function maskSources(layer: Layer, layers: Layer[]): { value: string; label: string }[] {
  const from = layer.mask?.layer;
  const around = groupsAround(layers, layer.id); // a layer cannot read a group it is in
  return [
    { value: "", label: "None" },
    { value: "image", label: maskSource(layer) === "image" ? "An image" : "An image…" },
    { value: layer.id, label: layer.kind === "group" ? "This group" : "This layer" },
    ...layers
      .filter((l) => l.id !== layer.id && !around.includes(l.id))
      .map((l) => ({ value: l.id, label: l.name }))
      .reverse(),
    ...(from && !layers.some((l) => l.id === from) ? [{ value: from, label: "A layer that is gone" }] : []),
  ];
}

export type MaskTile = "none" | "image" | "pixels" | "layer";

/** Which Source tile is lit: the brush while it paints this mask, else what the mask is made from. */
export function maskTile(layer: Layer, painting: boolean): MaskTile {
  if (painting) return "pixels";
  const mask = layer.mask;
  return !mask ? "none" : mask.layer ? "layer" : "image";
}

/** The layers a mask can be read from, under the Layer tile: this one, then the others top first. */
export function maskLayers(layer: Layer, layers: Layer[]): { value: string; label: string }[] {
  return maskSources(layer, layers).filter((o) => o.value !== "" && o.value !== "image");
}
