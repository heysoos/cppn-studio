import { describe, expect, it } from "vitest";
import { fanOut, pickLayers, placeGroup, type GroupMove } from "./multi";
import type { Command, CPPNLayer, Doc, Layer, NetChanges, Transform } from "./protocol";
import { applyLocal } from "./state/applyCmd";

const fs: { readFileSync(p: URL, enc: string): string } = await import(/* @vite-ignore */ "node:" + "fs");
const order = ["a", "b", "c", "d", "e"];
const T = (tx: number, ty: number, rotation = 0, scale = 1) => ({ tx, ty, rotation, scale_x: scale, scale_y: scale });

describe("pickLayers", () => {
  it("a plain click selects one layer", () => {
    expect(pickLayers(order, ["a", "b"], "b", "d", "only")).toEqual(["d"]);
  });
  it("Ctrl-click adds or removes one layer, the clicked one becoming the main one", () => {
    expect(pickLayers(order, ["a"], "a", "c", "toggle")).toEqual(["a", "c"]);
    expect(pickLayers(order, ["a", "c"], "c", "a", "toggle")).toEqual(["c"]);
    expect(pickLayers(order, ["a"], "a", "a", "toggle")).toEqual(["a"]); // never nothing
  });
  it("Shift-click selects everything from the main layer to the clicked one", () => {
    expect(pickLayers(order, ["b"], "b", "d", "range")).toEqual(["b", "c", "d"]);
    expect(pickLayers(order, ["d"], "d", "b", "range")).toEqual(["d", "c", "b"]);
    expect(pickLayers(order, [], null, "c", "range")).toEqual(["c"]);
  });
});

describe("placeGroup", () => {
  const starts = [
    { id: "a", transform: T(0, 0) },
    { id: "b", transform: T(1, 0, 0.5, 2) },
  ];
  it("moves every layer by the same amount", () => {
    expect(placeGroup(starts, { kind: "move", dx: 0.5, dy: -1 })).toEqual([
      { id: "a", transform: { tx: 0.5, ty: -1 } },
      { id: "b", transform: { tx: 1.5, ty: -1 } },
    ]);
  });
  it("rotates the group about one point, turning each layer too", () => {
    const [a, b] = placeGroup(starts, { kind: "rotate", pivot: [0, 0], angle: Math.PI / 2 });
    expect(a.transform).toEqual({ tx: 0, ty: 0, rotation: Math.PI / 2 });
    expect(b.transform.tx).toBeCloseTo(0);
    expect(b.transform.ty).toBeCloseTo(1);
    expect(b.transform.rotation).toBeCloseTo(0.5 + Math.PI / 2);
  });
  it("scales the group about one point, so the gaps between layers scale too", () => {
    expect(placeGroup(starts, { kind: "scale", pivot: [0, 0], factor: 3 })).toEqual([
      { id: "a", transform: { tx: 0, ty: 0, scale_x: 3, scale_y: 3 } },
      { id: "b", transform: { tx: 3, ty: 0, scale_x: 6, scale_y: 6 } },
    ]);
  });
  it("stretches a layer along its own axes, the gaps stretching too", () => {
    const [a, b] = placeGroup(starts.slice(0, 1).concat([{ id: "b", transform: T(1, 1) }]), { kind: "stretch", pivot: [0, 0], rotation: 0, fx: 2, fy: 0.5 });
    expect(a.transform).toEqual({ tx: 0, ty: 0, scale_x: 2, scale_y: 0.5 });
    expect(b.transform).toEqual({ tx: 2, ty: 0.5, scale_x: 2, scale_y: 0.5 });
  });
  it("swaps the axes of a layer a quarter turn off the frame", () => {
    const [a] = placeGroup([{ id: "a", transform: T(0, 0, Math.PI / 2) }], { kind: "stretch", pivot: [0, 0], rotation: 0, fx: 2, fy: 0.5 });
    expect(a.transform.scale_x).toBeCloseTo(0.5);
    expect(a.transform.scale_y).toBeCloseTo(2);
  });
  it("resizes evenly a layer turned at an angle to the frame, as a placement cannot shear", () => {
    const [b] = placeGroup([starts[1]], { kind: "stretch", pivot: [0, 0], rotation: 0, fx: 4, fy: 1 });
    expect(b.transform.scale_x).toBeCloseTo(4);
    expect(b.transform.scale_y).toBeCloseTo(4);
    expect(b.transform.tx).toBeCloseTo(4);
  });
  it("flips with a negative stretch", () => {
    const [a] = placeGroup([starts[0]], { kind: "stretch", pivot: [0, 0], rotation: 0, fx: -1, fy: 1 });
    expect(a.transform.scale_x).toBe(-1);
    expect(a.transform.scale_y).toBe(1);
  });
});

describe("placeGroup and the engine", () => {
  // the file the engine's tests read (tests/test_groups.py): what a drag shows is what an MCP command does
  const cases = JSON.parse(fs.readFileSync(new URL("../../tests/fixtures/place_group.json", import.meta.url), "utf-8")) as {
    name: string;
    from: Transform;
    how: { scale?: [number, number]; rotate?: number; move?: [number, number]; about?: [number, number] };
    to: Record<string, number>;
  }[];
  it.each(cases.map((c) => [c.name, c] as const))("%s", (_, { from, how, to }) => {
    const pivot = how.about ?? [0, 0];
    let t = from;
    const place = (move: GroupMove) => (t = { ...t, ...placeGroup([{ id: "a", transform: t }], move)[0].transform });
    if (how.scale) place(how.scale[0] === how.scale[1] ? { kind: "scale", pivot, factor: how.scale[0] } : { kind: "stretch", pivot, rotation: 0, fx: how.scale[0], fy: how.scale[1] });
    if (how.rotate) place({ kind: "rotate", pivot, angle: how.rotate });
    if (how.move) place({ kind: "move", dx: how.move[0], dy: how.move[1] });
    for (const [key, value] of Object.entries(to)) expect(t[key as keyof Transform], key).toBeCloseTo(value, 9);
  });
});

describe("fanOut", () => {
  const layers = [
    { id: "a", kind: "cppn" },
    { id: "b", kind: "image" },
    { id: "c", kind: "cppn" },
  ] as Layer[];
  it("applies a layer setting to every selected layer", () => {
    const cmd: Command = { op: "set_layer", id: "a", props: { opacity: 0.5 } };
    expect(fanOut(cmd, ["a", "b"], layers)).toEqual([cmd, { op: "set_layer", id: "b", props: { opacity: 0.5 } }]);
  });
  it("applies a network setting to the selected CPPN layers only", () => {
    const cmd: Command = { op: "set_net", id: "a", props: { coord_scale: 3 } };
    expect(fanOut(cmd, ["a", "b", "c"], layers)).toEqual([cmd, { op: "set_net", id: "c", props: { coord_scale: 3 } }]);
  });
  it("changes one group of weights on each layer and leaves its other groups", () => {
    const base = { widths: [32, 16, 8], inputs: ["x"], image_inputs: [], z_dim: 2, output: "rgb" };
    const own = { latent: { dist: "uniform", spread: 9, per: "none", nu: 3, k: 3 }, hidden: { dist: "normal", spread: 5, per: "in", nu: 3, k: 3 } };
    const doc = { layers: [{ id: "a", kind: "cppn", net: base }, { id: "b", kind: "cppn", net: { ...base, init_groups: own } }] } as unknown as Doc;
    const send = (props: NetChanges) => fanOut({ op: "set_net", id: "a", props }, ["a", "b"], doc.layers).reduce(applyLocal, doc).layers.map((l) => (l as CPPNLayer).net.init_groups);
    const [a, b] = send({ init_groups: { hidden: { dist: "uniform" } } });
    expect(Object.keys(a!)).toEqual(["hidden"]);
    expect(b).toEqual({ latent: own.latent, hidden: { ...own.hidden, dist: "uniform" } });
    expect(send({ init_groups: { hidden: null } })[1]).toEqual({ latent: own.latent });
    expect(send({ init: "normal" })).toEqual([{}, {}]); // a draw sets every group
  });
  it("leaves alone what belongs to one layer: its name, its placement, edits to an unselected layer", () => {
    for (const cmd of [
      { op: "set_layer", id: "a", props: { name: "x" } },
      { op: "set_layer", id: "a", props: { transform: { tx: 1 } } },
      { op: "set_layer", id: "c", props: { opacity: 0.5 } },
      { op: "set_z", id: "a", z: [0] },
    ] as Command[]) {
      expect(fanOut(cmd, ["a", "b"], layers)).toEqual([cmd]);
    }
  });
});
