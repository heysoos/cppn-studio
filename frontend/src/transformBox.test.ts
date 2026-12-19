import { describe, expect, it } from "vitest";
import { contentExtent, cursorFor, grabAt, layerBox, scalePivot } from "./transformBox";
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
    const box = layerBox({ tx: 1, ty: 0.5, rotation: Math.PI / 2, scale: 0.5 }, aspect);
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

  it("is left by choosing a tool", () => {
    useApp.getState().setTransforming(true);
    expect(useApp.getState().transforming).toBe(true);
    useApp.getState().setTool("rotate");
    expect(useApp.getState().transforming).toBe(false);
  });
});
