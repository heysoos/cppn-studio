// What a layer is made of. A layer of pixels is painted with the brush; the live layers (CPPN,
// fill, an imported image) are changed only through their settings, until they are rasterized.
import type { Layer } from "../protocol";

/** A pixel layer: the brush, fill and Delete change its own pixels. */
export function hasPixels(layer: Layer): boolean {
  return layer.kind === "pixels";
}

/** A layer drawn from a raster of its own (an imported image or a pixel layer). */
export function isRaster(layer: Layer): layer is Extract<Layer, { asset: string }> {
  return layer.kind === "image" || layer.kind === "pixels";
}

/** What a brush stroke would change: the mask, the layer's pixels, or nothing yet ("locked"):
 * pixels asked of a live layer, which first has to be rasterized or get a layer above it. */
export function brushTarget(layer: Layer, on: "mask" | "layer"): "mask" | "layer" | "locked" {
  if (on === "mask") return "mask";
  return hasPixels(layer) ? "layer" : "locked";
}

/** What the brush paints when it is picked (B, or the tool button): what it painted last. Pixels on a
 * live layer go on a new layer above it (strokeWhere), so the mask is only ever painted on purpose. */
export function brushOnPick(_layer: Layer | null, on: "mask" | "layer"): "mask" | "layer" {
  return on;
}

/** Where a stroke of this tool goes: on the layer ("here"), on a new pixel layer added above it in
 * the same undo step ("above"), or nowhere ("locked": erasing pixels a live layer does not have). */
export function strokeWhere(layer: Layer, on: "mask" | "layer", tool: "brush" | "eraser" | "fill"): "here" | "above" | "locked" {
  if (brushTarget(layer, on) !== "locked") return "here";
  return tool === "eraser" ? "locked" : "above";
}

export type LayerKind = Layer["kind"];

/** What a layer is, for its tag in the Layers list. Being a training target is shown beside it,
 * never instead of it: any kind of layer can be a target. */
export function layerKind(layer: Layer): LayerKind {
  return layer.kind;
}
