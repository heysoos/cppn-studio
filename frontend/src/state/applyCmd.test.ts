import { describe, expect, it } from "vitest";
import { type CPPNLayer } from "../protocol";
import { applyLocal } from "../state/applyCmd";
import { T0, cppn, doc } from "../testDocs";

describe("optimistic commands", () => {
  const d = doc(cppn("a"), cppn("b"));

  it("merges nested layer properties without touching other layers", () => {
    const out = applyLocal(d, { op: "set_layer", id: "a", props: { opacity: 0.4, transform: { tx: 0.3 } } });
    expect(out.layers[0].opacity).toBe(0.4);
    expect(out.layers[0].transform).toEqual({ ...T0, tx: 0.3 });
    expect(out.layers[1]).toBe(d.layers[1]);
    expect(d.layers[0].opacity).toBe(1);
  });

  it("applies network, latent, order, removal and canvas edits", () => {
    expect((applyLocal(d, { op: "set_net", id: "a", props: { coord_scale: 3 } }).layers[0] as CPPNLayer).net.coord_scale).toBe(3);
    expect((applyLocal(d, { op: "set_z", id: "a", z: [1, 2, 3, 4] }).layers[0] as CPPNLayer).z).toEqual([1, 2, 3, 4]);
    expect(applyLocal(d, { op: "move_layer", id: "a", index: 1 }).layers.map((l) => l.id)).toEqual(["b", "a"]);
    expect(applyLocal(d, { op: "remove_layer", id: "a" }).layers.map((l) => l.id)).toEqual(["b"]);
    expect(applyLocal(d, { op: "set_canvas", props: { dpi: 150 } }).canvas.dpi).toBe(150);
  });

  it("leaves the document alone for edits only the engine can resolve, and for unknown layers", () => {
    expect(applyLocal(d, { op: "add_cppn" })).toBe(d);
    expect(applyLocal(d, { op: "reseed", id: "a", seed: 5 })).toBe(d);
    expect(applyLocal(d, { op: "duplicate_layer", id: "a" })).toBe(d);
    expect(applyLocal(d, { op: "set_layer", id: "zzz", props: { opacity: 0 } })).toBe(d);
    expect(applyLocal(d, { op: "move_layer", id: "a", index: 9 })).toBe(d);
  });
});

describe("a new paint layer shows at once", () => {
  it("puts the paint layer above the named one before the engine answers, so the first stroke is drawn on it", () => {
    const d = doc(cppn("a"), cppn("b"));
    const out = applyLocal(d, { op: "add_paint", above: "a", id: "p" });
    expect(out.layers.map((l) => l.id)).toEqual(["a", "p", "b"]);
    const p = out.layers[1];
    expect(p).toMatchObject({ kind: "image", paint: true, visible: true, opacity: 1, blend: "normal", mask: null, clip: false, target: false, effects: [], transform: T0 });
    expect(p.name).toBe("Paint 3");
  });

  it("goes on top without `above`, and is left to the engine without an id", () => {
    const d = doc(cppn("a"));
    expect(applyLocal(d, { op: "add_paint", id: "p" }).layers.map((l) => l.id)).toEqual(["a", "p"]);
    expect(applyLocal(d, { op: "add_paint" })).toBe(d);
    expect(applyLocal(applyLocal(d, { op: "add_paint", id: "p" }), { op: "add_paint", id: "p" }).layers.length).toBe(2);
  });
});
