import { describe, expect, it } from "vitest";
import type { Doc, Effect, EffectParam, EffectSpec, Layer, StateMessage } from "../protocol";
import { applyLocal } from "../state/applyCmd";
import { useApp } from "../state/store";
import type { RawPicture } from "../render/ownLook";
import { chainRows, cutsOut, dropTo, duplicateCommand, removeCommand, isOutside, padToPoint, paramIcon, pickerLook, pickerPicture, pointToPad, stepKeyDown, tabLabel, trainingBadge, upToStep } from "./EffectsTab";
import { paramShown, paramValue } from "./catalogue";

const fx = (id: string, enabled = true, params: Effect["params"] = { radius: 0.02 }): Effect => ({ id, kind: "blur", enabled, params });
const layer = (effects: Effect[]): Layer => ({ id: "L", kind: "image", effects, effects_on: true }) as unknown as Layer;

const spec = (training: EffectSpec["training"], note = ""): EffectSpec =>
  ({ kind: "k", label: "K", group: "Blur", help: "", training, training_note: note, local: true, picture: "split", reach: 0, params: [], passes: [], icon: "", example: false }) as EffectSpec;

describe("chainRows", () => {
  it("splits the steps into rows read left to right", () => {
    expect(chainRows(7, 5)).toEqual([
      [0, 1, 2, 3, 4],
      [5, 6],
    ]);
    expect(chainRows(5, 5)).toEqual([[0, 1, 2, 3, 4]]);
    expect(chainRows(0, 5)).toEqual([]);
  });
});

describe("tabLabel", () => {
  it("counts the effects in the stack", () => {
    expect(tabLabel(layer([]))).toBe("Effects");
    expect(tabLabel(layer([fx("a"), fx("b"), fx("c", false)]))).toBe("Effects 3");
  });
});

describe("duplicateCommand", () => {
  it("adds the same kind with the same settings just after it", () => {
    expect(duplicateCommand(layer([fx("a"), fx("b", true, { radius: 0.05 })]), "b")).toEqual({ op: "add_effect", id: "L", kind: "blur", at: 2, params: { radius: 0.05 } });
  });
});

describe("trainingBadge", () => {
  it("marks surrogate and untrained effects, not exact ones", () => {
    expect(trainingBadge(spec("exact"))).toBeNull();
    expect(trainingBadge(spec("soft", "Trains through a smooth stand-in."))).toEqual({ label: "≈ surrogate", help: "Trains through a smooth stand-in." });
    expect(trainingBadge(spec("skip", "Training does not see it."))).toEqual({ label: "not trained", help: "Training does not see it." });
  });
});

describe("dropTo", () => {
  it("turns a drop slot into the final position", () => {
    expect(dropTo(4, 2)).toBe(2); // backwards: lands where the bar is
    expect(dropTo(1, 4)).toBe(3); // forwards: the step itself left a gap
    expect(dropTo(2, 2)).toBeNull(); // dropped where it was
    expect(dropTo(2, 3)).toBeNull();
  });
});

describe("effect commands applied locally", () => {
  const d: Doc = { canvas: { width_px: 10, height_px: 10, dpi: 72, background: null }, layers: [layer([fx("a"), fx("b"), fx("c")])] };
  const ids = (doc: Doc) => doc.layers[0].effects.map((e) => e.id);

  it("sets, moves and removes effects so the canvas shows them at once", () => {
    const set = applyLocal(d, { op: "set_effect", id: "L", effect: "b", props: { enabled: false, params: { radius: 0.07 } } });
    expect(set.layers[0].effects[1]).toEqual({ id: "b", kind: "blur", enabled: false, params: { radius: 0.07 } });
    expect(ids(applyLocal(d, { op: "move_effect", id: "L", effect: "a", to: 2 }))).toEqual(["b", "c", "a"]);
    expect(ids(applyLocal(d, { op: "remove_effect", id: "L", effect: "b" }))).toEqual(["a", "c"]);
    expect(applyLocal(d, { op: "add_effect", id: "L", kind: "blur" })).toBe(d); // the new id is the engine's
  });
});

describe("the selected effect", () => {
  it("follows a newly added effect", () => {
    const d: Doc = { canvas: { width_px: 10, height_px: 10, dpi: 72, background: null }, layers: [layer([fx("a"), fx("fx-new")])] };
    const msg: StateMessage = {
      type: "state",
      doc: d,
      renderKeys: {},
      maskKeys: {},
      undo: { canUndo: false, canRedo: false, undoLabel: null, redoLabel: null },
      project: { path: null, name: "Untitled", dirty: false },
      created: "fx-new",
    };
    useApp.getState().receive(msg);
    expect(useApp.getState().selectedEffect.L).toBe("fx-new");
    useApp.getState().selectEffect("L", "a");
    expect(useApp.getState().selectedEffect.L).toBe("a");
  });
});

describe("a step's pictures", () => {
  it("count the switched-on steps up to it: into a step is the ones before, out of it includes it", () => {
    const l = layer([fx("a"), fx("b", false), fx("c")]);
    expect([0, 1, 2].map((i) => upToStep(l, i))).toEqual([1, 1, 2]);
    expect(upToStep(l, -1)).toBe(0); // the plain layer
  });
});

describe("a picker tile", () => {
  const twirl = { kind: "twirl", group: "Distort", preview: {} } as unknown as EffectSpec;

  it("is the layer with that effect, at its preview settings, after the steps it has", () => {
    const l = { ...layer([fx("a"), fx("b", false)]), transform: {} } as unknown as Layer;
    const look = pickerLook(l, twirl);
    expect(look.effects_on).toBe(true);
    expect(look.effects.map((e) => [e.kind, e.enabled, e.params])).toEqual([["blur", true, { radius: 0.02 }], ["twirl", true, {}]]);
    const strong = pickerLook(l, { ...twirl, preview: { angle: 6 } } as EffectSpec);
    expect(strong.effects[1].params).toEqual({ angle: 6 });
  });

  it("leaves out the layer's steps while its effects are switched off", () => {
    const l = { ...layer([fx("a")]), effects_on: false, transform: {} } as unknown as Layer;
    expect(pickerLook(l, twirl).effects.map((e) => e.kind)).toEqual(["twirl"]);
  });
});

describe("a picker tile's picture", () => {
  const raw = (alpha: number) => ({ pixels: new Uint8ClampedArray(Array.from({ length: 10 * 5 * 4 }, (_, i) => (i % 4 === 3 ? alpha : 200))), width: 10, height: 5 }) as RawPicture;
  const shape = { kind: "outline", group: "Shape" } as EffectSpec;

  it("is cut to a sample shape for a Shape effect on an opaque layer", () => {
    const cut = pickerPicture(raw(255), shape)!;
    expect(cut.pixels[(2 * 10 + 5) * 4 + 3]).toBe(255); // the middle stays
    expect(cut.pixels[3]).toBe(0); // a corner is cut away
    expect(cut.pixels[(2 * 10 + 5) * 4]).toBe(200); // colours kept
  });

  it("is the layer itself for other effects, and for a layer with its own transparency", () => {
    const opaque = raw(255);
    expect(pickerPicture(opaque, { kind: "blur", group: "Blur" } as EffectSpec)).toBe(opaque);
    const see = raw(120);
    expect(pickerPicture(see, shape)).toBe(see);
    expect(pickerPicture(null, shape)).toBeNull();
  });

  it("counts Choke / spread with the Shape effects: it moves the shape's edge", () => {
    expect(pickerPicture(raw(255), { kind: "choke", group: "Alpha" } as EffectSpec)!.pixels[3]).toBe(0);
    expect(cutsOut({ kind: "choke", group: "Alpha" } as EffectSpec)).toBe(true);
    expect(cutsOut({ kind: "colour_to_alpha", group: "Alpha" } as EffectSpec)).toBe(false);
  });
});

describe("the centre pad", () => {
  const t = { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 };
  it("maps a layer point to the pad and back, over the canvas's rectangle", () => {
    const rect = { x0: -1.5, y0: -1, x1: 1.5, y1: 1 };
    expect(pointToPad([0, 0], t, rect)).toEqual([0.5, 0.5]);
    expect(pointToPad([1.5, 1], t, rect)).toEqual([1, 1]);
    const back = padToPoint([0.25, 0.75], t, rect);
    expect(back[0]).toBeCloseTo(-0.75, 9);
    expect(back[1]).toBeCloseTo(0.5, 9);
  });

  it("follows the layer's placement: the dot sits where the point shows on the canvas", () => {
    const moved = { tx: 0.5, ty: 0, rotation: Math.PI / 2, scale_x: 2, scale_y: 2 };
    const rect = { x0: -1, y0: -1, x1: 1, y1: 1 };
    const [u, v] = pointToPad([0.1, 0], moved, rect); // canvas: (0.5, 0.2)
    expect(u).toBeCloseTo(0.75, 9);
    expect(v).toBeCloseTo(0.6, 9);
    const q = padToPoint([u, v], moved, rect);
    expect(q[0]).toBeCloseTo(0.1, 9);
    expect(q[1]).toBeCloseTo(0, 9);
  });

  it("rounds the point it sets to three places", () => {
    expect(padToPoint([0.123456, 0.5], t, { x0: -1, y0: -1, x1: 1, y1: 1 })).toEqual([-0.753, 0]);
  });
});

describe("a step tile's keys", () => {
  const key = (k: string, fromChild = false) => {
    const tile = {};
    const prevented = { yes: false };
    return { e: { key: k, target: fromChild ? {} : tile, currentTarget: tile, preventDefault: () => (prevented.yes = true) }, prevented };
  };

  it("pick the step on Enter or Space, and Space does not scroll", () => {
    let picked = 0;
    const space = key(" ");
    stepKeyDown(space.e, () => picked++);
    expect(picked).toBe(1);
    expect(space.prevented.yes).toBe(true);
    stepKeyDown(key("Enter").e, () => picked++);
    expect(picked).toBe(2);
    stepKeyDown(key("a").e, () => picked++);
    expect(picked).toBe(2);
  });

  it("leave keys pressed on its own buttons to them", () => {
    let picked = 0;
    const space = key(" ", true);
    stepKeyDown(space.e, () => picked++);
    stepKeyDown(key("Enter", true).e, () => picked++);
    expect(picked).toBe(0);
    expect(space.prevented.yes).toBe(false);
  });
});

describe("a setting's icon", () => {
  const p = (name: string, kind: EffectParam["kind"], unit: EffectParam["unit"] = null, icon: string | null = null) => ({ name, kind, unit, icon }) as EffectParam;

  it("says what kind of setting it is", () => {
    expect(paramIcon(p("angle", "amount", "angle"))).toBe("angle");
    expect(paramIcon(p("angle", "amount", "turn"))).toBe("angle");
    expect(paramIcon(p("scale", "amount"))).toBe("scale");
    expect(paramIcon(p("radius", "amount", "size"))).toBe("radius");
    expect(paramIcon(p("size", "amount"))).toBe("radius");
    expect(paramIcon(p("centre", "point"))).toBe("centre");
    expect(paramIcon(p("midtones", "colour"))).toBe("swatch");
    expect(paramIcon(p("keep", "choice"))).toBe("choice");
    expect(paramIcon(p("coloured", "flag"))).toBe("flag");
    expect(paramIcon(p("softness", "amount"))).toBe("soft");
    expect(paramIcon(p("smooth", "amount", "size"))).toBe("soft");
    expect(paramIcon(p("falloff", "amount"))).toBe("soft");
    expect(paramIcon(p("levels", "amount"))).toBe("levels");
    expect(paramIcon(p("black", "amount"))).toBe("levels");
    expect(paramIcon(p("amount", "amount"))).toBe("amount");
    expect(paramIcon(p("strength", "amount"))).toBe("amount");
  });

  it("takes the spec's own icon first, when it names one the UI has", () => {
    expect(paramIcon(p("shift", "amount", "size", "shift"))).toBe("shift");
    expect(paramIcon(p("amount", "amount", null, "nope"))).toBe("amount");
  });
});

describe("removeCommand", () => {
  it("removes one step by id", () => {
    expect(removeCommand(layer([fx("a"), fx("b")]), "b")).toEqual({ op: "remove_effect", id: "L", effect: "b" });
  });
});

describe("isOutside", () => {
  const inside = { contains: (n: unknown) => n === "in" } as unknown as Node;
  it("is true only for a target outside the picker", () => {
    expect(isOutside(inside, "in" as unknown as EventTarget)).toBe(false);
    expect(isOutside(inside, "out" as unknown as EventTarget)).toBe(true);
    expect(isOutside(null, "out" as unknown as EventTarget)).toBe(false);
  });
});

describe("settings that lean on another", () => {
  const p = (over: Partial<EffectParam>): EffectParam => ({ name: "size", kind: "amount", label: "Width", help: "", default: 0.5, min: 0, max: 2, choices: [], unit: "size", ...over });
  const size = p({});
  const height = p({ name: "height", label: "Height", like: "size", when: ["direction", ["Both", "Vertical"]] });
  const direction = p({ name: "direction", kind: "choice", default: "Both", choices: ["Both", "Horizontal", "Vertical"], unit: null });
  const params = [direction, size, height];

  it("takes the other's value until it is set", () => {
    expect(paramValue(params, height, {})).toBe(0.5);
    expect(paramValue(params, height, { size: 0.3 })).toBe(0.3);
    expect(paramValue(params, height, { size: 0.3, height: 0.1 })).toBe(0.1);
  });

  it("is left out while the other's choice does not use it", () => {
    expect(paramShown(params, height, {})).toBe(true);
    expect(paramShown(params, height, { direction: "Horizontal" })).toBe(false);
    expect(paramShown(params, size, { direction: "Horizontal" })).toBe(true);
  });
});
