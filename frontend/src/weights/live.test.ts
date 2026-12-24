import { describe, expect, it } from "vitest";
import { bandAt, bandNames, bandScales, bandsOfColumn, condense, difference, gainAt, gradsFor, hasLink, hasNeuron, linkShare, neuronShare, percentile, smoothShares, stack } from "./live";
import type { Grads } from "./live";
import type { WeightLayer } from "./view";

const layer = (rows: number, cols: number, w: number[], b: number[] | null = null): WeightLayer => ({ rows, cols, w: Float32Array.from(w), b: b && Float32Array.from(b) });

describe("live weights", () => {
  it("scales each band by its own percentile, so a band with a small share still shows", () => {
    const s = bandScales([layer(1, 4, [1, 2, 3, 4]), layer(1, 4, [0.01, 0.02, 0.03, 0.04])], 0.5);
    expect(s[0]).toBe(2);
    expect(s[1]).toBeCloseTo(0.02);
    expect(bandScales([layer(1, 2, [0, 0])], 0.5)[0]).toBeGreaterThan(0);
  });

  it("condenses a band's inputs by group: the strongest member stands for the group", () => {
    const c = condense(layer(2, 3, [0.1, -0.9, 0.3, 0.5, 0.2, -0.4]), { names: ["ab", "c"], of: [0, 0, 1], members: [[0, 1], [2]] });
    expect(c.layer.cols).toBe(2);
    expect(Array.from(c.layer.w)).toEqual([-0.9, 0.3, 0.5, -0.4].map(Math.fround));
    expect(c.member(0, 0)).toBe(1);
    expect(c.member(1, 0)).toBe(0);
    expect(c.member(1, 1)).toBe(2);
  });

  it("finds the band under a share", () => {
    const st = stack([0.5, 0.3, 0.2]);
    expect(bandAt(st, 0.1)).toBe(0);
    expect(bandAt(st, 0.6)).toBe(1);
    expect(bandAt(st, 0.95)).toBe(2);
    expect(bandAt(st, 1.2)).toBeNull();
  });

  it("takes one chain from another, weight by weight and bias by bias", () => {
    const d = difference([layer(1, 2, [3, 1], [2])], [layer(1, 2, [1, 1], [0.5])]);
    expect(Array.from(d[0].w)).toEqual([2, 0]);
    expect(Array.from(d[0].b!)).toEqual([1.5]);
  });

  it("reads a percentile of sizes", () => {
    expect(percentile([1, -2, 3, -4, 5], 0.5)).toBe(3);
    expect(percentile([], 0.9)).toBe(0);
  });

  it("names each band by the columns it joins", () => {
    expect(bandNames(3)).toEqual(["Inputs → L1", "L1 → L2", "L2 → Out"]);
    expect(bandNames(1)).toEqual(["Inputs → Out"]);
  });

  it("smooths the shares and stacks them into bands", () => {
    const s = smoothShares(
      [
        [1, 0],
        [0, 1],
      ],
      0.5,
    );
    expect(s[1]).toEqual([0.5, 0.5]);
    expect(stack([0.25, 0.75])).toEqual([
      [0, 0.25],
      [0.25, 1],
    ]);
  });

  it("finds the bands a column touches: the weights into it and out of it", () => {
    expect(bandsOfColumn(0, 3)).toEqual([0]);
    expect(bandsOfColumn(1, 3)).toEqual([0, 1]);
    expect(bandsOfColumn(3, 3)).toEqual([2]);
  });

  it("gives a neuron's part of each band it touches, by gradient energy", () => {
    // band 0: 2 neurons x 1 input; band 1: 1 output x 2 neurons
    const push = [layer(2, 1, [3, 4]), layer(1, 2, [0, 2])];
    const parts = neuronShare(push, 1, 1);
    expect(parts[0]).toBeCloseTo(16 / 25);
    expect(parts[1]).toBeCloseTo(1);
    expect(linkShare(push, 0, 0, 0)).toBeCloseTo(9 / 25);
  });

  it("drags a gain through zero to negative: 80 px up adds 1", () => {
    expect(gainAt(0)).toBe(1);
    expect(gainAt(-80)).toBe(2);
    expect(gainAt(160)).toBe(-1);
  });
});

describe("a network reshaped after training", () => {
  const chain = (...sizes: number[]) => sizes.slice(1).map((rows, i) => layer(rows, sizes[i], new Array(rows * sizes[i]).fill(1)));
  const grads = { layers: chain(3, 4, 2, 2, 3) } as Grads;

  it("keeps gradients only for the network they were recorded on", () => {
    expect(gradsFor(grads, chain(3, 4, 2, 2, 3))).toBe(grads);
    expect(gradsFor(grads, chain(3, 4, 2, 3))).toBeNull(); // a layer less
    expect(gradsFor(grads, chain(3, 4, 2, 2, 2, 3))).toBeNull(); // a layer more
    expect(gradsFor(grads, chain(3, 4, 1, 2, 3))).toBeNull(); // a narrower layer
    expect(gradsFor(grads, chain(2, 4, 2, 2, 3))).toBeNull(); // an input less
    expect(gradsFor(null, chain(3, 4))).toBeNull();
  });

  it("knows which neurons and links are still there", () => {
    const sizes = [3, 4, 3];
    expect(hasNeuron(sizes, { col: 2, i: 2 })).toBe(true);
    expect(hasNeuron(sizes, { col: 2 })).toBe(true); // a whole column
    expect(hasNeuron(sizes, { col: 3 })).toBe(false);
    expect(hasNeuron(sizes, { col: 3, i: 0 })).toBe(false);
    expect(hasNeuron(sizes, { col: 1, i: 4 })).toBe(false);
    expect(hasLink(sizes, { l: 1, i: 2, j: 3 })).toBe(true);
    expect(hasLink(sizes, { l: 2, i: 0, j: 0 })).toBe(false);
    expect(hasLink(sizes, { l: 1, i: 3, j: 0 })).toBe(false);
  });
});
