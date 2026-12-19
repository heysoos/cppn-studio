import { describe, expect, it } from "vitest";
import { decodeFrame, encodeFrame } from "./protocol";

describe("frame codec", () => {
  it("round-trips a header and its pixels", () => {
    const pixels = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const frame = decodeFrame(encodeFrame({ kind: "layer", layer: "a", req: 3, width: 2, height: 1, final: true }, pixels));
    expect(frame.header).toEqual({ kind: "layer", layer: "a", req: 3, width: 2, height: 1, final: true });
    expect(Array.from(frame.pixels)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });
});
