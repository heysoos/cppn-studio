// Where a text layer's pixels are. Its layout is in text pixels: canvas pixels at layer scale 1,
// x right and y down from the layer's origin (the first baseline's start for point text, the
// box's top-left corner for paragraph text). One layer unit is half the canvas height.
import type { Affine, Region, Transform } from "../protocol";
import { compose, invert } from "../gl/affine";
import type { Extent } from "../transformBox";

/** Text pixels in one layer unit. */
export const unitOf = (canvas: { height_px: number }) => canvas.height_px / 2;

/** Text pixels -> document. */
export function textToDoc(t: Transform, unit: number): Affine {
  const [c, s] = [Math.cos(t.rotation) / unit, Math.sin(t.rotation) / unit];
  return [c * t.scale_x, s * t.scale_x, -s * t.scale_y, c * t.scale_y, t.tx, t.ty];
}

export function docToText(t: Transform, unit: number): Affine {
  return invert(textToDoc(t, unit));
}

/** Text pixels -> CSS pixels in the canvas view. */
export function textToScreen(t: Transform, unit: number, view: { cx: number; cy: number; zoom: number }, size: { width: number; height: number }): Affine {
  const z = view.zoom;
  return compose([z, 0, 0, z, size.width / 2 - view.cx * z, size.height / 2 - view.cy * z], textToDoc(t, unit));
}

/** Text pixels -> pixels of a raster covering `region` (pixel edges at whole numbers). */
export function textToRegion(t: Transform, unit: number, region: Region): Affine {
  const dx = (region.x1 - region.x0) / region.width;
  const dy = (region.y1 - region.y0) / region.height;
  return compose([1 / dx, 0, 0, 1 / dy, -region.x0 / dx, -region.y0 / dy], textToDoc(t, unit));
}

/** A paragraph box dragged between two document points (the layer unturned, at scale 1). */
export function boxFromDrag(a: [number, number], b: [number, number], unit: number): { transform: Transform; box: [number, number] } {
  const x0 = Math.min(a[0], b[0]);
  const y0 = Math.min(a[1], b[1]);
  return { transform: { tx: x0, ty: y0, rotation: 0, scale_x: 1, scale_y: 1 }, box: [Math.abs(b[0] - a[0]) * unit, Math.abs(b[1] - a[1]) * unit] };
}

/** Text-pixel bounds -> the layer's own frame, for the transform box. */
export function textExtent(bounds: [number, number, number, number], unit: number): Extent {
  return [bounds[0] / unit, bounds[1] / unit, bounds[2] / unit, bounds[3] / unit];
}
