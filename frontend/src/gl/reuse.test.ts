import { describe, expect, it } from "vitest";
import type { Layer } from "../protocol";
import { lookOf, planFrame, same, sharedGroups } from "./reuse";

const layer = (more: object = {}) => ({ id: "a", name: "A", kind: "cppn", visible: true, opacity: 1, blend: "normal", net: { alpha: false }, z: [0], train: null, trained_steps: 0, effects: [], ...more }) as unknown as Layer;

describe("reusing the last frame", () => {
  it("knows a layer the engine sent again, and sees what changes how it is drawn", () => {
    expect(lookOf(layer())).toBe(lookOf(layer()));
    expect(lookOf(layer({ trained_steps: 9, name: "B" }))).toBe(lookOf(layer())); // its picture says when the network changed
    for (const more of [{ opacity: 0.5 }, { blend: "screen" }, { visible: false }, { transform: { tx: 1 } }, { effects: [{ kind: "blur" }] }, { mask: { asset: "m" } }]) expect(lookOf(layer(more))).not.toBe(lookOf(layer()));
  });

  it("compares signatures entry by entry", () => {
    const raster = {};
    expect(same(["x", raster], ["x", raster])).toBe(true);
    expect(same(["x", raster], ["x", {}])).toBe(false);
    expect(same(["x"], ["x", raster])).toBe(false);
    expect(sharedGroups([["a"], ["b"], ["c"]], [["a"], ["x"], ["c"]])).toBe(1);
  });

  it("starts a drag's frames from what lies under the dragged layer", () => {
    const [a, b, d] = [["a"], ["b"], ["d"]];
    // the first frame draws everything; the second, with c changed, too, and keeps a and b
    expect(planFrame([a, b, ["c1"], d], [], [])).toEqual({ from: 0, keep: 0 });
    expect(planFrame([a, b, ["c2"], d], [a, b, ["c1"], d], [])).toEqual({ from: 0, keep: 2 });
    // from then on only c and what is over it
    expect(planFrame([a, b, ["c3"], d], [a, b, ["c2"], d], [a, b])).toEqual({ from: 2, keep: 0 });
  });

  it("moves what is kept when another layer starts to change", () => {
    const [a, b, c] = [["a"], ["b"], ["c"]];
    expect(planFrame([a, b, c, ["d2"]], [a, b, c, ["d1"]], [a])).toEqual({ from: 1, keep: 3 }); // higher up: more is kept
    expect(planFrame([a, ["b2"], c], [a, b, c], [a, b])).toEqual({ from: 0, keep: 1 }); // lower down: what was kept is stale
  });

  it("keeps nothing new when nothing changed", () => {
    expect(planFrame([["a"], ["b"]], [["a"], ["b"]], [["a"]])).toEqual({ from: 1, keep: 0 });
  });
});
