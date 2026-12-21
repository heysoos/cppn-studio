import { describe, expect, it } from "vitest";
import { initTiles, rememberTile } from "./initTiles";

const pic = (n: number) => ({ n }) as never;

describe("the starting-weights tiles kept for a return to the section", () => {
  it("are the pictures last drawn for the same layer and settings", () => {
    rememberTile("L", "k1", "classic", pic(1));
    rememberTile("L", "k1", "normal", pic(2));
    expect(initTiles("L", "k1")).toEqual(new Map([["classic", pic(1)], ["normal", pic(2)]]));
  });
  it("are none once the layer or its settings differ", () => {
    expect(initTiles("L", "k2")).toBeNull();
    expect(initTiles("M", "k1")).toBeNull();
  });
  it("start over when the settings change", () => {
    rememberTile("L", "k2", "classic", pic(3));
    expect(initTiles("L", "k2")).toEqual(new Map([["classic", pic(3)]]));
    expect(initTiles("L", "k1")).toBeNull();
  });
});
