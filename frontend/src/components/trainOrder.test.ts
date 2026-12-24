import { describe, expect, it } from "vitest";
import src from "./TrainTab.tsx?raw";

describe("the Train tab's sections", () => {
  it("put Sampling right below Goals", () => {
    const order = [...src.matchAll(/^\s{10}name: "([^"]+)",\r?$/gm)].map((m) => m[1]);
    expect(order).toEqual(["Objectives", "Sampling", "Learning", "Optimiser", "Warmup and gradients"]);
  });
});
