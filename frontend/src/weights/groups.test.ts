import { describe, expect, it } from "vitest";
import fixture from "../../../tests/fixtures/weight_groups.json";
import type { GroupEntry, WeightGroup } from "../protocol";
import { rerolls } from "../kit/netEdit";
import { paramTotal, spread } from "./draws";
import { axisFor, countShort, distAllowed, groupDefault, groupEntry, GROUPS, groupsChanged, groupShapes, groupsIn, groupSize, joinParts, markOf, sampleParts, spreadAt, splitParts, unitSpread, withGroup, type GroupNet } from "./groups";
import type { WeightLayer } from "./view";

const net: GroupNet = { widths: [128, 12, 4], inputs: ["x", "y", "r"], image_inputs: [], z_dim: 16, fourier: false, fourier_dim: 8, output: "rgb", alpha: false, seed: 3, init: "classic" };

describe("how the draw has each group", () => {
  it("is what the engine says (net/groups.py, the same fixture)", () => {
    for (const { net: of, groups } of fixture) {
      const n = { ...net, ...of } as GroupNet;
      for (const [g, { fans, ...want }] of Object.entries(groups)) {
        const got = groupDefault(n, g as WeightGroup);
        expect(got).toEqual({ ...want, spread: expect.closeTo(want.spread, 9) });
        expect(groupShapes(n, g as WeightGroup).map((s) => [s.fanIn, s.fanOut])).toEqual(fans);
      }
    }
  });

  it("counts every number once", () => {
    for (const n of [net, { ...net, fourier: true }, { ...net, widths: [16] }, { ...net, output: "mono" as const, alpha: true }]) expect(GROUPS.reduce((s, g) => s + groupSize(n, g.value), 0)).toBe(paramTotal({ ...n, activation: "tanh" }));
  });

  it("has nothing hidden and no biases with one layer", () => {
    expect(groupsIn(net)).toHaveLength(5);
    expect(groupsIn({ ...net, widths: [16] })).toEqual(["inputs", "latent", "readout"]);
    expect(groupsChanged({ ...net, widths: [16], init_groups: { hidden: groupDefault(net, "hidden") } })).toEqual([]);
  });
});

describe("changing a group", () => {
  it("keeps the spread when the distribution changes", () => {
    const next = withGroup(net, "inputs", { dist: "normal" });
    expect(next.inputs).toEqual({ ...groupDefault(net, "inputs"), dist: "normal" });
  });
  it("is no change once it is back to what the draw has", () => {
    const n = { ...net, init_groups: withGroup(net, "hidden", { dist: "sparse", k: 7 }) };
    expect(Object.keys(withGroup(n, "hidden", { dist: "normal" }))).toEqual([]); // whatever k was left at
    expect(Object.keys(withGroup(n, "hidden", null))).toEqual([]);
    expect(Object.keys(withGroup(n, "biases", { spread: 2 })).sort()).toEqual(["biases", "hidden"]);
  });
  it("starts a trained network again, as another draw does", () => {
    expect(rerolls({ init_groups: {} })).toBe(true);
  });
  it("offers the biases only what needs no matrix", () => {
    expect((["uniform", "normal", "student_t", "sparse", "orthogonal"] as const).filter((d) => distAllowed("biases", d))).toEqual(["uniform", "normal", "student_t"]);
  });
});

describe("sampled numbers", () => {
  const wide = { ...net, widths: [400, 300, 200] };
  const measured = (g: WeightGroup, e: Partial<GroupEntry>) => spread(sampleParts({ ...wide, init_groups: withGroup(wide, g, e) })[g]);
  it("spread as the entry says, for every distribution but the heavy-tailed", () => {
    for (const dist of ["uniform", "normal", "sparse", "orthogonal"] as const)
      for (const g of ["inputs", "hidden", "latent"] as const)
        for (const per of ["none", "in", "avg"] as const) expect(measured(g, { dist, spread: 1.7, per }) / (1.7 * unitSpread(wide, g, per)), `${g} ${dist} ${per}`).toBeCloseTo(1, 0.6);
  });
  it("are thinned alike in every group of a very wide network", () => {
    const n = { ...net, widths: [4096, 4096, 4096] };
    const parts = sampleParts(n);
    expect(joinParts(parts).length).toBeLessThan(61_000);
    expect(parts.hidden.length / joinParts(parts).length).toBeCloseTo(groupSize(n, "hidden") / paramTotal({ ...n, activation: "tanh" }), 2);
  });
});

describe("the engine's weights by group", () => {
  const layer = (rows: number, cols: number, v: number, b: number | null): WeightLayer => ({ rows, cols, w: new Float32Array(rows * cols).fill(v), b: b === null ? null : new Float32Array(rows).fill(b) });
  it("takes each number to its group", () => {
    const first = layer(3, 5, 1, null);
    for (let r = 0; r < 3; r++) for (let c = 3; c < 5; c++) first.w[r * 5 + c] = 2; // the latent's columns
    const parts = splitParts([first, layer(2, 3, 3, 4), layer(3, 2, 5, null)], 2);
    expect(Object.fromEntries(Object.entries(parts).map(([g, v]) => [g, Array.from(v)]))).toEqual({ inputs: Array(9).fill(1), latent: Array(6).fill(2), hidden: Array(6).fill(3), biases: [4, 4], readout: Array(6).fill(5) });
  });
  it("thins many without missing any column", () => {
    const l = layer(100, 10, 0, null);
    for (let i = 0; i < 1000; i++) l.w[i] = i % 10;
    const parts = splitParts([l, layer(1, 1, 0, null)], 2, 101); // a step of 10, the row's length
    expect(new Set(parts.inputs)).toEqual(new Set([0, 1, 2, 3, 4, 5, 6, 7]));
    expect(new Set(parts.latent)).toEqual(new Set([8, 9]));
  });
});

describe("the marks", () => {
  it("stand at a uniform draw's ends, and one spread out for the rest", () => {
    expect(markOf(net, "inputs", groupEntry(net, "inputs"))).toBeCloseTo(1);
    expect(markOf(net, "hidden", groupEntry(net, "hidden"))).toBeCloseTo(1);
    expect(markOf(net, "latent", groupEntry(net, "latent"))).toBeCloseTo(1 / 4);
  });
  it("set the spread that puts them there", () => {
    for (const g of groupsIn(net)) {
      const e = groupEntry(net, g);
      expect(markOf(net, g, { ...e, spread: spreadAt(net, g, e, 0.8) })).toBeCloseTo(0.8, 2);
    }
    expect(spreadAt(net, "hidden", groupEntry(net, "hidden"), 0)).toBe(0);
  });
  it("have an axis with room to pull them out, which stays put while they can be read on it", () => {
    expect(axisFor(1)).toBe(4);
    expect(axisFor(0.18)).toBe(1);
    expect(axisFor(0)).toBe(1);
    expect(axisFor(1.9, 4)).toBe(4);
    expect(axisFor(2.5, 4)).toBe(8);
    expect(axisFor(0.05, 4)).toBe(0.25);
  });
});

it("counts fit the list", () => {
  expect([44, 1584, 65536, 999_960, 16_777_216].map(countShort)).toEqual(["44", "1,584", "65.5k", "1.0M", "16.8M"]);
});
