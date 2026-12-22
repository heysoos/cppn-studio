import { beforeEach, describe, expect, it } from "vitest";
import { ShownExtents, contentExtent, cursorFor, cutBox, grabAt, layerBox, maskExtent, scalePivot, stretchAt, strokeExtent, type Extent } from "./transformBox";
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
  /** What the engine has said each image shows. */
  let said: Record<string, Extent | null>;
  let shown: ShownExtents;
  const image = (asset: string, id = "p") => ({ id, asset });
  const of = (asset: string, lastAck: number, id = "p") => shown.of(image(asset, id), lastAck);
  beforeEach(() => {
    said = { "": null };
    shown = new ShownExtents((l) => said[l.asset]);
  });

  it("takes the stroke in at once, and until the engine has said what the new image shows", () => {
    said.a = was;
    shown.grow(image("a"), 1, 0, dab);
    expect(of("a", 0)).toEqual(both); // the old image, the stroke not answered
    expect(of("b", 1)).toEqual(both); // the new image, nothing said of it yet
    shown.copy("p", "q");
    expect(of("b", 1, "q")).toEqual(both);
    said.b = [-0.5, -0.1, 0.89, 0.6];
    expect(of("b", 1)).toEqual(said.b);
    expect(of("c", 2)).toEqual(said.b);
  });

  it("is not the stroke alone on a layer whose image nothing is known of: that may hold more", () => {
    shown.grow(image("a"), 1, 0, dab);
    shown.copy("p", "q");
    for (const id of ["p", "q"]) {
      expect(of("a", 0, id)).toBeUndefined();
      expect(of("b", 1, id)).toBeUndefined();
    }
    said.a = was; // said late: of the image that was painted on
    for (const id of ["p", "q"]) {
      expect(of("a", 0, id)).toEqual(both);
      expect(of("b", 1, id)).toEqual(both);
    }
  });

  it("is the stroke's own on an empty layer, one just made or one known to be empty", () => {
    for (const asset of ["", "blank"]) {
      said.blank = null;
      shown = new ShownExtents((l) => said[l.asset]);
      expect(of(asset, 0)).toBeNull();
      shown.grow(image(asset), 1, 0, dab);
      expect(of(asset, 0)).toEqual(dab);
      expect(of("b", 1)).toEqual(dab);
    }
  });

  it("takes in strokes made one after the other, answered or not", () => {
    shown.grow(image(""), 1, 0, dab);
    shown.grow(image(""), 2, 0, [0, 0, 0.1, 0.1]);
    expect(of("", 0)).toEqual([0, 0, 0.9, 0.6]);
    shown.grow(image("b"), 3, 2, was); // on the image of the first two, not known yet
    expect(of("b", 2)).toEqual([-0.5, -0.1, 0.9, 0.6]);
  });

  it("lets go of a stroke that was undone, known image or not", () => {
    shown.grow(image("a"), 1, 0, dab);
    expect(of("a", 2)).toBeUndefined();
    said.a = was;
    expect(of("a", 2)).toEqual(was);
    shown.grow(image("a"), 3, 2, dab);
    expect(of("a", 4)).toEqual(was);
    shown.grow(image("a"), 5, 4, [0, 0, 0.1, 0.1]);
    expect(of("a", 4)).toEqual(was); // the undone one is not in it
  });

  it("measures a stroke in the layer's own frame, as far as the canvas goes", () => {
    near(strokeExtent({ ...T0, tx: 0.2, scale_x: -0.5 }, [[0.2, 0], [0.7, 0.1]], 0.1, 1.5), [-1.2, -0.1, 0.2, 0.2]);
    near(strokeExtent({ ...T0, rotation: Math.PI / 2 }, [[0, 0], [0, 0.5]], 0.1, 1.5), [-0.1, -0.1, 0.6, 0.1]);
    near(strokeExtent(T0, [[1.4, 0]], 0.3, 1.5), [1.1, -0.3, 1.5, 0.3]);
  });
});

const fs: { readFileSync(p: URL, enc: string): string } = await import(/* @vite-ignore */ "node:" + "fs");
describe("the box of a masked layer", () => {
  const cases = JSON.parse(fs.readFileSync(new URL("../../tests/fixtures/mask_extent.json", import.meta.url), "utf-8")) as { name: string; frame: any; content: any; mask: any; to: number[] | null }[];
  it.each(cases)("$name, as the engine has it", ({ frame, content, mask, to }) => {
    const got = maskExtent(frame, content, mask);
    if (!to) expect(got).toBeNull();
    else got!.forEach((v, i) => expect(v).toBeCloseTo(to[i], 9));
  });
  it("is cut to what the mask shows, turned with the layer; and whole when they do not meet", () => {
    const t = { tx: 0.3, ty: 0, rotation: 0.5, scale_x: 2, scale_y: 1 };
    const whole = layerBox(t, 1.5);
    const cut = cutBox(t, whole, [-1000, -0.5, 0.5, 0.5]);
    layerBox(t, 1.5, [-1.5, -0.5, 0.5, 0.5]).corners.forEach(([x, y], i) => {
      expect(cut.corners[i][0]).toBeCloseTo(x, 9);
      expect(cut.corners[i][1]).toBeCloseTo(y, 9);
    });
    expect(cutBox(t, whole, [5, 5, 6, 6])).toBe(whole);
  });
});
