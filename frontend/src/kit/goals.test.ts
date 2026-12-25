import { describe, expect, it } from "vitest";
import { afterRemove, selectedGoal } from "./goals";
import { aimsAtFile, describeObjective, goalBadge, goalItem, goalName, isRegulariser, METHODS, OTHER_GOALS, REGULARISER_GOALS, SOURCES, type GoalMethod, type GoalSource } from "../settings/objectives";
import { newObjective } from "../protocol";

describe("goal tiles", () => {
  it("shows the chosen goal's settings, or the first goal's when none is chosen or it is gone", () => {
    expect(selectedGoal(["a", "b", "c"], "b")).toBe("b");
    expect(selectedGoal(["a", "b", "c"], null)).toBe("a");
    expect(selectedGoal(["a", "b", "c"], "gone")).toBe("a");
    expect(selectedGoal([], "a")).toBeNull();
  });

  it("after a goal is removed, chooses the one that took its place, else the one before", () => {
    expect(afterRemove(["a", "b", "c"], "b")).toBe("c");
    expect(afterRemove(["a", "b", "c"], "c")).toBe("b");
    expect(afterRemove(["a"], "a")).toBeNull();
  });
});

describe("+ Goal: a source, then a method", () => {
  const sources = Object.keys(SOURCES) as GoalSource[];
  const methods = Object.keys(METHODS) as GoalMethod[];

  it("every source can be matched by every method, and makes the goal it names", () => {
    for (const source of sources)
      for (const method of methods) {
        const item = goalItem(source, method);
        const o = item.make({ asset: "a1", layer: "L2" });
        expect([o.kind, o.source]).toEqual([METHODS[method].kind, source === "image" ? "image" : source]);
        expect(goalName(o)).toBe(item.label);
        expect(item.help.length).toBeGreaterThan(20);
        expect(item.pick).toBe(source === "image");
        if (source === "layer") expect([o.layer, item.needs]).toEqual(["L2", expect.arrayContaining(["other-layer"])]);
        expect(item.needs?.includes("style") ?? false).toBe(method === "style");
      }
  });

  it("an image's detail aims at the image's spectrum", () => {
    expect(goalItem("image", "detail").make({ asset: "a1" }).spectrum).toBe("image");
  });

  it("names are plain nouns: no articles, no 'its'", () => {
    const names = [...sources.flatMap((s) => methods.map((m) => goalItem(s, m).label)), ...OTHER_GOALS.map((g) => g.label)];
    for (const name of names) expect(name).not.toMatch(/^(a|an|its|the) /i);
    expect(new Set(names).size).toBe(names.length);
  });

  it("the other goals are a vignette, a falloff of detail and holding the network", () => {
    const made = OTHER_GOALS.map((g) => g.make());
    expect(made.map((o) => [o.kind, o.source])).toEqual([["image", "vignette"], ["spectral", "image"], ["anchor", "image"]]);
    expect(made[1].spectrum).toBe("slope");
    expect(OTHER_GOALS.map((g) => goalName(g.make()))).toEqual(OTHER_GOALS.map((g) => g.label));
  });

  it("a vignette fades transparency on a layer that has it, otherwise brightness", () => {
    const vignette = OTHER_GOALS[0];
    expect(vignette.needs ?? []).not.toContain("alpha");
    expect(vignette.make({ alpha: true }).channels).toBe("a");
    expect(vignette.make({ alpha: false }).channels).toBe("rgb");
  });

  it("anchors are what the Original source and Weight anchor make", () => {
    for (const m of methods) expect(describeObjective(goalItem("original", m).make()).anchor).toBe(true);
    expect(describeObjective(newObjective("anchor", null)).anchor).toBe(true);
    expect(describeObjective(goalItem("image", "pixels").make({ asset: "a" })).anchor).toBe(false);
  });

  it("the regularisers act on the weights, are no anchors and start at strength 1", () => {
    const made = REGULARISER_GOALS.map((g) => g.make());
    expect(made.map((o) => o.kind)).toEqual(["range", "smooth", "l1", "l2", "neurons", "wiring"]);
    expect(REGULARISER_GOALS.map((g) => g.label)).toEqual(["Range", "Smooth", "L1", "L2", "Whole neurons", "Wiring"]);
    for (const o of made) {
      expect(isRegulariser(o)).toBe(true);
      expect(o.weight).toBe(1);
      expect(describeObjective(o)).toMatchObject({ category: "weights", anchor: false, name: goalName(o) });
      expect(goalBadge(o)).toBe(null);
      expect(aimsAtFile(o)).toBe(false);
    }
    expect(REGULARISER_GOALS.map((g) => goalName(g.make()))).toEqual(REGULARISER_GOALS.map((g) => g.label));
    expect(isRegulariser(newObjective("anchor", null))).toBe(false);
  });

  it("a spectrum toward a falloff, with no image, is called Falloff", () => {
    expect(goalName(newObjective("spectral", null))).toBe("Falloff");
  });
});

describe("goal kind badges", () => {
  it("each goal shows the icon it was picked by in the + Goal menu", async () => {
    const o = (kind: Parameters<typeof newObjective>[0], source: Parameters<typeof newObjective>[2] = "image", asset: string | null = "x") => newObjective(kind, asset, source);
    expect(goalBadge(o("image"))).toBe("image");
    expect(goalBadge(o("image", "layers"))).toBe("layers");
    expect(goalBadge(o("image", "layer"))).toBe("layer");
    expect(goalBadge(o("image", "original"))).toBe("original");
    expect(goalBadge(o("image", "vignette", null))).toBe("vignette");
    expect(goalBadge(o("style"))).toBe("style");
    expect(goalBadge(o("style", "original"))).toBe("style");
    expect(goalBadge(o("spectral"))).toBe("detail");
    expect(goalBadge(o("spectral", "image", null))).toBe("falloff");
    expect(goalBadge(o("anchor", "image", null))).toBe("anchor");
  });
});
