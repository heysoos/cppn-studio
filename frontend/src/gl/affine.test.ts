import { describe, expect, it } from "vitest";
import { apply, compose, docToUv, fromAffine, invert, layerLookup, pictureReplaced, localAffine, maskAffine, maskLookup, placeAffine, reproject, sizeOf, toMat3, withSize } from "../gl/affine";
import { type Layer, type Transform } from "../protocol";
import { T0, cppn } from "../testDocs";

describe("affine", () => {
  const t: Transform = { tx: 1, ty: 0, rotation: Math.PI / 2, scale_x: 2, scale_y: 2 };

  it("matches the engine's layer-space mapping", () => {
    const [x, y] = apply(localAffine(t), 1, 2);
    expect(x).toBeCloseTo(1, 9);
    expect(y).toBeCloseTo(0, 9);
    [1, 0, 0, 1, 0, 0].forEach((v, i) => expect(localAffine(T0)[i]).toBeCloseTo(v, 12));
  });

  it("inverts and composes", () => {
    const m = localAffine({ tx: -0.2, ty: 0.5, rotation: 0.3, scale_x: 0.7, scale_y: 0.7 });
    const [x, y] = apply(compose(invert(m), m), 0.37, -1.2);
    expect(x).toBeCloseTo(0.37, 9);
    expect(y).toBeCloseTo(-1.2, 9);
  });

  it("re-projects to the identity when the transform has not changed", () => {
    const r = reproject(localAffine(t), localAffine(t));
    [1, 0, 0, 1, 0, 0].forEach((v, i) => expect(r[i]).toBeCloseTo(v, 9));
  });

  it("looks up the old raster at the place the content came from", () => {
    // The layer was rendered at tx = 0 and has since been dragged 0.25 to the right:
    // what is now at x = 1 was at x = 0.75 in the raster.
    const r = reproject(localAffine(T0), localAffine({ ...T0, tx: 0.25 }));
    const [x, y] = apply(r, 1, 0.5);
    expect(x).toBeCloseTo(0.75, 9);
    expect(y).toBeCloseTo(0.5, 9);
  });

  it("maps document points to texture coordinates of the rendered region", () => {
    const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 300, height: 200 };
    const m = docToUv(localAffine(T0), localAffine(T0), region);
    expect(apply(m, -1.5, -1).map((v) => +v.toFixed(9))).toEqual([0, 0]);
    expect(apply(m, 1.5, 1).map((v) => +v.toFixed(9))).toEqual([1, 1]);
    expect(Array.from(toMat3([1, 2, 3, 4, 5, 6]))).toEqual([1, 2, 0, 3, 4, 0, 5, 6, 1]);
  });

  it("chains a linked mask through the layer transform, and leaves an unlinked one in document space", () => {
    const mask = { asset: "a", transform: { ...T0, ty: 0.1 }, invert: false, linked: false, channel: "alpha" as const };
    const layer = cppn("a", { transform: { ...T0, tx: 0.5 }, mask });
    expect(apply(maskAffine(layer), 1, 1).map((v) => +v.toFixed(9))).toEqual([1, 0.9]);
    const linked = { ...layer, mask: { ...mask, linked: true } };
    expect(apply(maskAffine(linked), 1, 1).map((v) => +v.toFixed(9))).toEqual([0.5, 0.9]);
  });
});

describe("pictures made from an image that has since been replaced", () => {
  const region = { x0: -1.5, y0: -1, x1: 1.5, y1: 1, width: 300, height: 200 };
  const mask = { asset: "old", transform: { ...T0, ty: 0.1 }, invert: true, linked: true, channel: "luma" as const };
  const before = cppn("a", { transform: { ...T0, tx: 0.5 }, mask });
  const raster = { toLocal: maskAffine(before), region, asset: "old", invert: true };
  const asRendered = docToUv(raster.toLocal, raster.toLocal, region);

  it("shows a mask as it was rendered while a stroke's rebuilt mask is on its way", () => {
    // the engine redrew the inverted mask the right way up, on the canvas: new image, new placement, no invert
    const after = { ...before, mask: { ...mask, asset: "new", invert: false, transform: { ...T0, tx: -0.5 } } };
    const look = maskLookup(after, raster);
    expect(look.invert).toBe(true);
    look.uv.forEach((v, i) => expect(v).toBeCloseTo(asRendered[i], 9));
  });

  it("follows the mask's switches and placement at once while the image is the same", () => {
    const after = { ...before, mask: { ...mask, invert: false, transform: { ...T0, ty: 0.3 } } };
    const look = maskLookup(after, raster);
    expect(look.invert).toBe(false);
    const moved = docToUv(raster.toLocal, maskAffine(after), region);
    look.uv.forEach((v, i) => expect(v).toBeCloseTo(moved[i], 9));
    expect(moved[5]).not.toBeCloseTo(asRendered[5], 6);
  });

  it("shows a pixel layer where it was rendered until its redrawn picture arrives", () => {
    const image = { ...cppn("p", { transform: { ...T0, tx: 0.5 } }), kind: "image" as const, asset: "old" } as unknown as Layer;
    const shown = { toLocal: localAffine(image.transform), region, asset: "old" };
    const redrawn = { ...image, asset: "new", transform: T0 } as Layer; // put back on the canvas by the stroke
    layerLookup(redrawn, shown).forEach((v, i) => expect(v).toBeCloseTo(docToUv(shown.toLocal, shown.toLocal, region)[i], 9));
    const dragged = { ...image, transform: { ...T0, tx: 0.75 } } as Layer;
    layerLookup(dragged, shown).forEach((v, i) => expect(v).toBeCloseTo(docToUv(shown.toLocal, localAffine(dragged.transform), region)[i], 9));
    // a network's picture has no image behind it: it always follows the layer
    const net = cppn("n", { transform: { ...T0, tx: 0.75 } });
    layerLookup(net, { toLocal: shown.toLocal, region }).forEach((v, i) => expect(v).toBeCloseTo(docToUv(shown.toLocal, localAffine(net.transform), region)[i], 9));
  });

  it("shows a network's picture where it was rendered, with its mask, once Apply mask or Rasterize made it pixels", () => {
    const moved = cppn("n", { transform: { ...T0, tx: -0.2, ty: -0.1 }, mask });
    const shown = { toLocal: localAffine(moved.transform), region };
    expect(pictureReplaced(moved, shown)).toBe(false);
    // the engine froze it into pixels on the canvas: new image, placement reset, mask gone
    const frozen = { ...moved, kind: "pixels" as const, asset: "baked", transform: T0, mask: null } as unknown as Layer;
    expect(pictureReplaced(frozen, shown)).toBe(true);
    layerLookup(frozen, shown).forEach((v, i) => expect(v).toBeCloseTo(docToUv(shown.toLocal, shown.toLocal, region)[i], 9));
    // the mask raster it was drawn with is read as it was rendered too
    const look = maskLookup(frozen, raster);
    expect(look.invert).toBe(true);
    look.uv.forEach((v, i) => expect(v).toBeCloseTo(asRendered[i], 9));
    // once the new picture is here it follows the layer again
    expect(pictureReplaced(frozen, { ...shown, asset: "baked" })).toBe(false);
    // undo makes it a network again: the frozen picture stays where it was rendered until redrawn
    expect(pictureReplaced(moved, { toLocal: localAffine(T0), region, asset: "baked" })).toBe(true);
  });
});

describe("stretched and flipped placements", () => {
  const t: Transform = { tx: 0.3, ty: -0.2, rotation: 0.7, scale_x: 2, scale_y: -0.5 };
  it("places a layer point by stretching, turning, then moving", () => {
    const [x, y] = apply(placeAffine(t), 1, 1);
    const [u, v] = [2 * 1, -0.5 * 1];
    expect(x).toBeCloseTo(0.3 + Math.cos(0.7) * u - Math.sin(0.7) * v, 12);
    expect(y).toBeCloseTo(-0.2 + Math.sin(0.7) * u + Math.cos(0.7) * v, 12);
  });
  it("takes a document point back to the layer", () => {
    const [x, y] = apply(placeAffine(t), 0.4, -0.9);
    const [u, v] = apply(localAffine(t), x, y);
    expect(u).toBeCloseTo(0.4, 12);
    expect(v).toBeCloseTo(-0.9, 12);
  });
  it("reads a placement back from its affine, flips included", () => {
    const back = fromAffine(placeAffine(t));
    for (const k of ["tx", "ty", "rotation", "scale_x", "scale_y"] as const) expect(back[k]).toBeCloseTo(t[k], 12);
  });
  it("sizes by the geometric mean, keeping the stretch and flip", () => {
    expect(sizeOf(t)).toBeCloseTo(1, 12);
    const big = withSize(t, 3);
    expect(big.scale_x / big.scale_y).toBeCloseTo(-4, 12);
    expect(sizeOf(big)).toBeCloseTo(3, 12);
  });
});
