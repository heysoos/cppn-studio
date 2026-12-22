import { describe, expect, it } from "vitest";
import { contentExtent, cursorFor, grabAt, layerBox, scalePivot, ShownExtents, strokeExtent, stretchAt, type Extent } from "./transformBox";
import { useApp } from "./state/store";
import { T0 } from "./testDocs";

describe("the transform box", () => {
  const aspect = 1.5;
  const near = (got: number[], want: number[]) => got.forEach((v, i) => expect(v).toBeCloseTo(want[i], 9));

  it("is the canvas itself for a layer that has not been moved", () => {
    const box = layerBox(T0, aspect);
    near(box.centre, [0, 0]);
    near(box.corners.flat(), [-1.5, -1, 1.5, -1, 1.5, 1, -1.5, 1]);
  });

  it("follows the layer when it is moved, scaled and turned", () => {
    const box = layerBox({ tx: 1, ty: 0.5, rotation: Math.PI / 2, scale_x: 0.5, scale_y: 0.5 }, aspect);
    near(box.centre, [1, 0.5]);
    near(box.corners[0], [1.5, -0.25]); // the top-left corner, a quarter turn on and at half size
    near(box.corners[2], [0.5, 1.25]);
  });

  it("grabs a corner to scale, the inside to move and the outside to turn", () => {
    const box = layerBox(T0, aspect);
    expect(grabAt(box, 1.48, 0.97, 0.05)).toEqual({ kind: "scale", handle: 2 });
    expect(grabAt(box, 0.2, -0.3, 0.05)).toEqual({ kind: "move" });
    expect(grabAt(box, 1.9, 0, 0.05)).toEqual({ kind: "rotate" });
    const turned = layerBox({ ...T0, rotation: Math.PI / 4 }, aspect);
    expect(grabAt(turned, 1.4, 0.9, 0.05)).toEqual({ kind: "rotate" }); // inside the canvas, outside the turned box
  });

  it("scales from the opposite corner, or from the centre when asked", () => {
    const box = layerBox({ ...T0, tx: 0.2 }, aspect);
    near(scalePivot(box, 2, false), box.corners[0]);
    near(scalePivot(box, 1, false), box.corners[3]);
    near(scalePivot(box, 2, true), [0.2, 0]);
  });

  it("frames only what an image layer shows", () => {
    // a 100 x 50 image contain-fits a 1.5 canvas at half extents (1.5, 0.75); its opaque part is the middle half
    const extent = contentExtent(100, 50, aspect, [0.25, 0.25, 0.75, 0.75]);
    near(extent, [-0.75, -0.375, 0.75, 0.375]);
    const box = layerBox({ ...T0, tx: 1 }, aspect, extent);
    near(box.corners.flat(), [0.25, -0.375, 1.75, -0.375, 1.75, 0.375, 0.25, 0.375]);
    near(box.centre, [1, 0]);
    near(contentExtent(100, 50, aspect, null), [-1.5, -0.75, 1.5, 0.75]); // nothing opaque: the whole image
  });

  it("frames a grown raster by the frame it covers, not by fitting it to the canvas", () => {
    // a raster that grew: it covers [-3, -1, 1, 2] in its layer's own units
    near(contentExtent(400, 300, aspect, [0.25, 0, 0.5, 1 / 3], [-3, -1, 1, 2]), [-2, -1, -1, 0]);
    near(contentExtent(400, 300, aspect, null, [-3, -1, 1, 2]), [-3, -1, 1, 2]);
  });

  it("has a handle in the middle of each edge that scales from the opposite edge", () => {
    const box = layerBox(T0, aspect);
    expect(grabAt(box, 0.02, -0.98, 0.05)).toEqual({ kind: "scale", handle: 4 }); // top
    expect(grabAt(box, 1.49, 0.01, 0.05)).toEqual({ kind: "scale", handle: 5 }); // right
    near(scalePivot(box, 4, false), [0, 1]);
    near(scalePivot(box, 5, false), [-1.5, 0]);
  });

  it("shows a cursor for what a press would do", () => {
    const box = layerBox(T0, aspect);
    expect(cursorFor({ kind: "move" }, box)).toBe("move");
    expect(cursorFor({ kind: "rotate" }, box)).toBe("var(--cursor-rotate)");
    expect(cursorFor({ kind: "scale", handle: 5 }, box)).toBe("ew-resize");
    expect(cursorFor({ kind: "scale", handle: 4 }, box)).toBe("ns-resize");
    const square = layerBox(T0, 1);
    expect(cursorFor({ kind: "scale", handle: 0 }, square)).toBe("nwse-resize");
    expect(cursorFor({ kind: "scale", handle: 1 }, square)).toBe("nesw-resize");
    const turned = layerBox({ ...T0, rotation: Math.PI / 2 }, aspect);
    expect(cursorFor({ kind: "scale", handle: 5 }, turned)).toBe("ns-resize"); // the right edge, turned a quarter, faces down
  });

  it("shows diagonal arrows on every corner of a wide box, straight ones on its edges, turned with the layer", () => {
    // a line of text: much wider than tall, so the corners lie close to the horizontal from the centre
    const wide = layerBox(T0, 1.5, [-1, -0.1, 1, 0.1]);
    expect([0, 1, 2, 3].map((h) => cursorFor({ kind: "scale", handle: h }, wide))).toEqual(["nwse-resize", "nesw-resize", "nwse-resize", "nesw-resize"]);
    expect([4, 5, 6, 7].map((h) => cursorFor({ kind: "scale", handle: h }, wide))).toEqual(["ns-resize", "ew-resize", "ns-resize", "ew-resize"]);
    const tall = layerBox({ ...T0, scale_y: 6 }, 1.5, [-0.1, -1, 0.1, 1]);
    expect([0, 1, 2, 3].map((h) => cursorFor({ kind: "scale", handle: h }, tall))).toEqual(["nwse-resize", "nesw-resize", "nwse-resize", "nesw-resize"]);
    // turned 45 degrees: the corners point straight along the axes, the edges diagonally
    const turned = layerBox({ ...T0, rotation: Math.PI / 4 }, 1.5, [-1, -0.1, 1, 0.1]);
    expect([0, 1, 2, 3].map((h) => cursorFor({ kind: "scale", handle: h }, turned))).toEqual(["ns-resize", "ew-resize", "ns-resize", "ew-resize"]);
    expect([4, 5].map((h) => cursorFor({ kind: "scale", handle: h }, turned))).toEqual(["nesw-resize", "nwse-resize"]);
    // flipped: still diagonal
    const flipped = layerBox({ ...T0, scale_x: -1 }, 1.5, [-1, -0.1, 1, 0.1]);
    expect([0, 1].map((h) => cursorFor({ kind: "scale", handle: h }, flipped))).toEqual(["nesw-resize", "nwse-resize"]);
  });

  it("is left by choosing a tool", () => {
    useApp.getState().setTransforming(true);
    expect(useApp.getState().transforming).toBe(true);
    useApp.getState().setTool("marquee");
    expect(useApp.getState().transforming).toBe(false);
  });
});

describe("stretching with the box's handles", () => {
  const aspect = 1.5;
  const box = layerBox(T0, aspect); // corners (-1.5,-1) (1.5,-1) (1.5,1) (-1.5,1)
  const near = (got: number, want: number) => expect(got).toBeCloseTo(want, 9);

  it("a side handle stretches its own axis only, about the opposite side", () => {
    const right = stretchAt(box, 5, 3, 0.4, 0, false, false);
    expect(right.pivot).toEqual([-1.5, 0]);
    near(right.fx, 1.5);
    near(right.fy, 1);
    const bottom = stretchAt(box, 6, 0.7, 2, 0, false, false);
    near(bottom.fx, 1);
    near(bottom.fy, 1.5);
  });

  it("a corner stretches both axes freely", () => {
    const s = stretchAt(box, 2, 3, 0, 0, false, false);
    expect(s.pivot).toEqual([-1.5, -1]);
    near(s.fx, 1.5);
    near(s.fy, 0.5);
  });

  it("Shift on a corner keeps the aspect", () => {
    const s = stretchAt(box, 2, 3, 0, 0, true, false);
    near(s.fx, s.fy);
    near(s.fx, (4.5 * 3 + 1 * 2) / (9 + 4));
  });

  it("Alt stretches about the centre", () => {
    const s = stretchAt(box, 5, 3, 0, 0, false, true);
    expect(s.pivot).toEqual([0, 0]);
    near(s.fx, 2);
  });

  it("dragging past the pivot flips", () => {
    const s = stretchAt(box, 5, -3, 0, 0, false, false);
    near(s.fx, -0.5);
    near(s.fy, 1);
  });

  it("stretches along a turned layer's own axes", () => {
    const t = { ...T0, rotation: Math.PI / 2 };
    const turned = layerBox(t, aspect);
    // the layer's right edge points down the screen after a quarter turn
    const [hx, hy] = [turned.corners[1][0] / 2 + turned.corners[2][0] / 2, turned.corners[1][1] / 2 + turned.corners[2][1] / 2];
    near(hx, 0);
    near(hy, 1.5);
    const s = stretchAt(turned, 5, 0.3, 3, t.rotation, false, false);
    near(s.fx, 1.5);
    near(s.fy, 1);
  });

  it("never reaches a zero size", () => {
    const s = stretchAt(box, 5, -1.5, 0, 0, false, false);
    expect(Math.abs(s.fx)).toBeGreaterThan(0);
  });
});

describe("the box of a layer just painted on", () => {
  const near = (got: number[], want: number[]) => want.forEach((v, i) => expect(got[i]).toBeCloseTo(v, 9));
  const [was, dab]: Extent[] = [[-0.5, -0.1, 0.5, 0.1], [0.4, 0.2, 0.9, 0.6]];
  const both = [-0.5, -0.1, 0.9, 0.6];

  it("takes the stroke in at once, and until the engine has said what the new image shows", () => {
    const shown = new ShownExtents();
    expect(shown.of("p", was, 0)).toEqual(was);
    shown.paint("p", 1, dab);
    expect(shown.of("p", was, 0)).toEqual(both); // the old image, the stroke not answered
    expect(shown.of("p", undefined, 1)).toEqual(both); // the new image, nothing said of it yet
    shown.copy("p", "q");
    expect(shown.of("q", undefined, 1)).toEqual(both);
    expect(shown.of("p", [-0.5, -0.1, 0.89, 0.6], 1)).toEqual([-0.5, -0.1, 0.89, 0.6]);
    expect(shown.of("p", undefined, 2)).toEqual([-0.5, -0.1, 0.89, 0.6]);
  });

  it("is the stroke's own on an empty layer, and unknown without one", () => {
    const shown = new ShownExtents();
    expect(shown.of("p", null, 0)).toBeUndefined();
    shown.paint("p", 1, dab);
    expect(shown.of("p", null, 0)).toEqual(dab);
  });

  it("lets go of a stroke that was undone", () => {
    const shown = new ShownExtents();
    shown.of("p", was, 0);
    shown.paint("p", 1, dab);
    expect(shown.of("p", was, 2)).toEqual(was);
  });

  it("measures a stroke in the layer's own frame, as far as the canvas goes", () => {
    near(strokeExtent({ ...T0, tx: 0.2, scale_x: -0.5 }, [[0.2, 0], [0.7, 0.1]], 0.1, 1.5), [-1.2, -0.1, 0.2, 0.2]);
    near(strokeExtent({ ...T0, rotation: Math.PI / 2 }, [[0, 0], [0, 0.5]], 0.1, 1.5), [-0.1, -0.1, 0.6, 0.1]);
    near(strokeExtent(T0, [[1.4, 0]], 0.3, 1.5), [1.1, -0.3, 1.5, 0.3]);
  });
});
