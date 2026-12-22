// Every setting the UI shows is described once, as data. These checks keep new ones consistent:
// each has a label, a help text, a default it can be reset to, and a control that fits its kind.
import { describe, expect, it } from "vitest";
import { newObjective, type Objective } from "../protocol";
import { ALL_SETTINGS } from "./registry";
import { problems, type SettingSpec } from "./spec";
import { CATEGORIES, describeObjective, OBJECTIVE, weightBar } from "./objectives";
import { TRAIN } from "./train";
import { DEFAULT_TRAIN, type TrainSpec } from "../protocol";

describe("setting specs", () => {
  const entries = Object.entries(ALL_SETTINGS).flatMap(([group, specs]) => Object.entries(specs).map(([key, spec]) => [`${group}.${key}`, spec as SettingSpec] as const));

  it("there are some", () => expect(entries.length).toBeGreaterThan(10));

  it.each(entries)("%s is complete", (_key, spec) => expect(problems(spec)).toEqual([]));

  it("flags a spec with no help, a default out of range, or a missing option", () => {
    expect(problems({ kind: "amount", label: "X", help: "", min: 0, max: 1, default: 0.5 })).toContain("no help text");
    expect(problems({ kind: "amount", label: "X", help: "Long enough help.", min: 0, max: 1, default: 2 })).toContain("default outside its range");
    expect(problems({ kind: "amount", label: "X", help: "Long enough help.", min: 0, max: 1, default: 0.5, log: true })).toContain("a log scale needs a minimum above 0");
    expect(problems({ kind: "choice", label: "X", help: "Long enough help.", default: "c", options: [{ value: "a", label: "A" }] })).toContain("default is not one of its options");
    expect(problems({ kind: "amount", label: "X", help: "The strip shows the colour.", min: 0, max: 1, default: 0.5 })).toContain("help promises a strip it does not have");
    expect(problems({ kind: "flag", label: "X", help: "Feeds waves in. Starts the network again.", default: false, rebuilds: true })[0]).toMatch(/repeats/);
  });
});

describe("training goals", () => {
  const cases: [Objective["kind"], Objective["source"], string, boolean][] = [
    ["image", "image", "pixels", false],
    ["image", "layers", "pixels", false],
    ["image", "vignette", "pixels", false],
    ["image", "original", "pixels", true],
    ["style", "image", "texture", false],
    ["style", "original", "texture", true],
    ["spectral", "image", "texture", false],
    ["anchor", "image", "weights", true],
    ["map", "image", "pixels", false],
    ["map", "original", "pixels", true],
  ];
  it.each(cases)("%s from %s is %s, anchored %s", (kind, source, category, anchor) => {
    const d = describeObjective(newObjective(kind, null, source));
    expect(d.category).toBe(category);
    expect(d.anchor).toBe(anchor);
    expect(d.name.length).toBeGreaterThan(2);
    expect(d.help.length).toBeGreaterThan(20);
  });

  it("names a goal by its source and method", () => {
    expect(describeObjective(newObjective("style", null, "original")).name).toBe("Original style");
    expect(describeObjective(newObjective("anchor", null)).name).toBe("Weight anchor");
  });

  it("every category has a colour token and help", () => {
    for (const c of Object.values(CATEGORIES)) {
      expect(c.colour).toMatch(/^var\(--c-cat-/);
      expect(c.help.length).toBeGreaterThan(20);
    }
  });
});

describe("training settings", () => {
  it("say the mask toggle is about this layer's own mask, not the target's transparency", () => {
    const spec = ALL_SETTINGS.train?.mask_aware;
    expect(spec?.kind).toBe("flag");
    expect(spec?.label).toBe("Mask only");
    expect(spec?.help).toMatch(/this layer's mask/);
    expect(spec?.help).toMatch(/No effect without a mask/);
  });
});

describe("train tab", () => {
  it("each training setting starts where the engine does", () => {
    for (const [key, spec] of Object.entries(TRAIN)) {
      if (key in DEFAULT_TRAIN) expect([key, spec.default]).toEqual([key, DEFAULT_TRAIN[key as keyof TrainSpec]]);
    }
    expect(Object.keys(TRAIN)).toEqual(expect.arrayContaining(["lr", "lr_decay", "optimizer", "resolution", "z_noise", "coord_noise", "grad_norm"]));
  });

  it("each objective setting starts where a new objective does", () => {
    const fresh = newObjective("image", null);
    for (const [key, spec] of Object.entries(OBJECTIVE)) expect([key, spec.default]).toEqual([key, fresh[key as keyof Objective]]);
    expect(Object.keys(OBJECTIVE)).toEqual(expect.arrayContaining(["weight", "detail", "outside", "feather", "edge", "size", "softness", "metric", "fit"]));
  });

  it("the weight bar grows with the weight, 0 to 1 across the slider's range", () => {
    expect(weightBar(OBJECTIVE.weight.min)).toBeCloseTo(0);
    expect(weightBar(OBJECTIVE.weight.max)).toBeCloseTo(1);
    expect(weightBar(1)).toBeCloseTo(0.5);
    expect(weightBar(10)).toBeGreaterThan(weightBar(1));
  });
});

describe("schedule and gradient settings", () => {
  const keys = ["warmup", "schedule", "lr_end", "clip_norm", "first_lr", "grad_norm"] as const;
  it.each(keys)("%s is described briefly, without gestures, and starts where the engine does", (key) => {
    const spec = (TRAIN as Record<string, SettingSpec>)[key];
    expect(spec).toBeDefined();
    expect(spec.help.length).toBeLessThanOrEqual(120);
    expect(spec.help).not.toMatch(/\b(click|drag|hover|press|right-click|scroll)\b/i);
    expect(spec.default).toEqual(DEFAULT_TRAIN[key as keyof TrainSpec]);
  });

  it("the old per-tensor option says what it does", () => {
    expect(TRAIN.grad_norm.label).toMatch(/equalise/i);
    expect(TRAIN.clip_norm.label).toMatch(/clip/i);
  });
});

describe("setting icons", () => {
  it("the layer's place, turn and size, and the network's input scale, show icons", async () => {
    const { LAYER } = await import("./layer");
    const { NETWORK } = await import("./network");
    expect([LAYER.tx.icon, LAYER.ty.icon, LAYER.rotation.icon, LAYER.scale.icon]).toEqual(["posX", "posY", "rotate", "scale"]);
    expect(NETWORK.zoom.icon).toBe("scale");
    expect([LAYER.mask_invert.icon, LAYER.mask_linked.icon]).toEqual(["contrast", "link"]);
  });
  it("every icon a setting names is drawn", async () => {
    const { isIconName } = await import("../effects/icons");
    const named = Object.values(ALL_SETTINGS).flatMap((specs) => Object.values(specs) as SettingSpec[]).filter((s) => "icon" in s && s.icon);
    for (const s of named) expect(isIconName((s as { icon: string }).icon)).toBe(true);
  });
});

describe("training rows have icons", () => {
  it("where a step looks is called Area, and its choices and the resolutions are drawn", async () => {
    const { isIconName } = await import("../effects/icons");
    expect(TRAIN.sampling.label).toBe("Area");
    for (const o of [...TRAIN.sampling.options, ...TRAIN.resolution.options, ...TRAIN.schedule.options]) expect([o.value, isIconName(o.glyph)]).toEqual([o.value, true]);
    expect(new Set(TRAIN.resolution.options.map((o) => o.glyph)).size).toBe(TRAIN.resolution.options.length);
  });

  it("the learning, warmup and sampling rows each name an icon that is drawn", async () => {
    const { isIconName } = await import("../effects/icons");
    const keys = ["lr", "lr_decay", "decay_every", "warmup", "lr_end", "clip_norm", "ema", "first_lr", "fourier_anneal", "patches", "patch_min", "patch_max", "emphasis", "scatter_points", "z_noise", "coord_noise", "mask_aware", "whole_canvas"] as const;
    for (const k of keys) expect([k, isIconName((TRAIN[k] as { icon?: string }).icon)]).toEqual([k, true]);
    expect(TRAIN.mask_aware.icon).toBe("mask");
  });
});
