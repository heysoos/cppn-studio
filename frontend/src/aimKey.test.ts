// What a goal's pictures and chart are drawn again on: everything the engine draws them from
// (Trainer._source_key and what aim() and chart() read).
import { describe, expect, it } from "vitest";
import { DEFAULT_TRAIN, newObjective, type Doc, type Objective } from "./protocol";
import { aimKey, chartKey, type Looks } from "./training";

const cppn = (id: string) =>
  ({ id, kind: "cppn", visible: true, opacity: 1, blend: "normal", target: false, clip: false, mask: null, effects_on: true, effects: [{ id: "e", kind: "blur", enabled: true, params: { radius: 1 } }], transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, net: { widths: [8], coord_scale: 2, output: "rgb", alpha: false, z_scale: 1, inputs: ["x"] }, z: [0, 0], train: { ...DEFAULT_TRAIN }, trained_steps: 0 }) as never;
const looks = (): Looks => ({ doc: { canvas: { width_px: 900, height_px: 600 }, layers: [cppn("L"), cppn("T")] } as unknown as Doc, anchors: { L: 1 }, renderKeys: { L: "l1", T: "t1" }, maskKeys: {} }) as Looks;
type Change = (s: any, o: any) => void; // eslint-disable-line @typescript-eslint/no-explicit-any
const changes = (key: (s: Looks, o: Objective) => string, o: Objective, change: Change) => {
  const s = looks();
  const mine = structuredClone(o);
  const before = key(s, mine);
  change(s, mine);
  return key(s, mine) !== before;
};
const plain = (s: Looks, o: Objective) => aimKey(s, "L", o, "plain");
const own = (s: any) => s.doc.layers[0]; // eslint-disable-line @typescript-eslint/no-explicit-any

describe("a goal's picture", () => {
  const OWN: Record<string, Change> = {
    "latent values": (s) => (own(s).z = [1, 0]),
    "coordinate scale": (s) => (own(s).net.coord_scale = 3),
    "output model": (s) => (own(s).net.output = "hsv"),
    alpha: (s) => (own(s).net.alpha = true),
    "latent scale": (s) => (own(s).net.z_scale = 2),
    inputs: (s) => (own(s).net.inputs = ["y"]),
    place: (s) => (own(s).transform.tx = 1),
    effects: (s) => (own(s).effects[0].params.radius = 2),
    "effects switched off": (s) => (own(s).effects_on = false),
    "training through effects": (s) => (own(s).train.through_effects = !own(s).train.through_effects),
    "Use current": (s) => (s.anchors.L = 2),
  };
  for (const kind of ["image", "style", "spectral", "anchor", "map"] as const)
    it(`of a kept original follows the settings it is drawn through (${kind})`, () => {
      const o = newObjective(kind, null, "original");
      for (const [what, change] of Object.entries(OWN)) expect(changes(plain, o, change), what).toBe(true);
      // but not every training step: the kept weights are what is drawn
      expect(changes(plain, o, (s) => (s.renderKeys.L = "l2"))).toBe(false);
    });
  it("of an original not kept yet follows the layer", () => {
    expect(changes((s, o) => plain({ ...s, anchors: {} }, o), newObjective("image", null, "original"), (s) => (s.renderKeys.L = "l2"))).toBe(true);
  });
  it("of a vignette follows its size and softness", () => {
    const o = newObjective("image", null, "vignette");
    expect(changes(plain, o, (_, o) => (o.size = 0.3))).toBe(true);
    expect(changes(plain, o, (_, o) => (o.softness = 0.1))).toBe(true);
  });
  it("of a file follows the file and its placement; of a falloff, its slope", () => {
    const o = newObjective("image", "a", "image");
    expect(changes(plain, o, (_, o) => (o.asset = "b"))).toBe(true);
    expect(changes(plain, o, (_, o) => (o.fit = "stretch"))).toBe(true);
    expect(changes(plain, { ...newObjective("spectral", null, "image"), spectrum: "slope" }, (_, o) => (o.beta = 1))).toBe(true);
  });
  it("of other layers follows how they look and are arranged, not this layer's own look", () => {
    for (const source of ["layers", "layer"] as const) {
      const o = { ...newObjective("image", null, source), layer: "T" };
      expect(changes(plain, o, (s) => (s.renderKeys.T = "t2"))).toBe(true);
      expect(changes(plain, o, (s) => (s.doc.layers[1].target = true))).toBe(true);
      expect(changes(plain, o, (s) => (s.renderKeys.L = "l2"))).toBe(false);
    }
  });
});

describe("a goal's chart", () => {
  it("also follows the layer now, its effects included", () => {
    const o = newObjective("image", "a", "image");
    const key = (s: Looks, o: Objective) => chartKey(s, "L", o);
    expect(changes(key, o, (s) => (s.renderKeys.L = "l2"))).toBe(true);
    expect(changes(key, o, OWN_EFFECT)).toBe(true);
    expect(changes(key, o, (s) => (own(s).train.through_effects = !own(s).train.through_effects))).toBe(true);
    expect(changes(key, o, (_, o) => (o.metric = "ssim"))).toBe(true);
  });
});
const OWN_EFFECT: Change = (s) => (own(s).effects[0].params.radius = 2);
