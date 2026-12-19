import { beforeEach, describe, expect, it } from "vitest";
import { TIP_PRESETS } from "../render/tips";
import { DEFAULT_BRUSH, brushKey, colourKey, swatchColours, forMask, pickTip, strokeCommand, tipOf, type Brush } from "./brush";
import { useApp } from "./store";

const brush: Brush = { ...DEFAULT_BRUSH, size: 0.3, opacity: 0.8, colour: "#ff0000", background: "#0000ff" };

describe("the brush's settings", () => {
  it("picks a preset tip, keeping size, opacity and colours", () => {
    const next = { ...brush, ...pickTip("airbrush") };
    expect(tipOf(next)).toEqual(TIP_PRESETS.airbrush.tip);
    expect(next.flow).toBe(TIP_PRESETS.airbrush.flow);
    expect(next.tipName).toBe("airbrush");
    expect([next.size, next.opacity, next.colour, next.background]).toEqual([0.3, 0.8, "#ff0000", "#0000ff"]);
  });

  it("a mask takes only the mask tips: a pixel-only tip turns into the hard round", () => {
    expect(forMask({ ...brush, ...pickTip("spatter") })).toEqual(pickTip("hard"));
    expect(forMask({ ...brush, ...pickTip("chalk") })).toBeNull();
  });

  it("sizes with [ and ], hardness with Shift, opacity with the digits", () => {
    expect(brushKey(brush, "]", false, false, "brush")!.size).toBeCloseTo(0.36);
    expect(brushKey(brush, "[", false, false, "brush")!.size).toBeCloseTo(0.25);
    expect(brushKey({ ...brush, size: 2 }, "]", false, false, "brush")!.size).toBe(2);
    expect(brushKey({ ...brush, hardness: 0.5 }, "]", true, false, "brush")).toEqual({ hardness: 0.75 });
    expect(brushKey({ ...brush, hardness: 0.5 }, "{", true, false, "brush")).toEqual({ hardness: 0.25 });
    expect(brushKey({ ...brush, hardness: 0.9 }, "}", true, false, "brush")).toEqual({ hardness: 1 });
    expect(brushKey({ ...brush, hardness: 0.1 }, "[", true, false, "eraser")).toEqual({ hardness: 0 });
    expect(brushKey(brush, "5", false, false, "brush")).toEqual({ opacity: 0.5 });
    expect(brushKey(brush, "0", false, false, "eraser")).toEqual({ opacity: 1 });
    expect(brushKey(brush, "q", false, false, "brush")).toBeNull();
  });

  it("swaps the colours with X, and on a mask hide and reveal", () => {
    expect(brushKey(brush, "x", false, false, "brush")).toEqual({ colour: "#0000ff", background: "#ff0000" });
    expect(brushKey({ ...brush, erase: true }, "x", false, true, "brush")).toEqual({ erase: false });
    expect(brushKey({ ...brush, erase: false }, "x", false, true, "brush")).toEqual({ erase: true });
  });

  it("sends the tip with every stroke; the eraser erases pixels and hides a mask", () => {
    const at: [number, number][] = [[0, 0]];
    const painted = strokeCommand({ ...brush, erase: true }, "brush", "layer", "a", at, 9);
    expect(painted).toMatchObject({ op: "paint", id: "a", on: "layer", erase: false, colour: "#ff0000", size: 0.3, opacity: 0.8, flow: brush.flow, seed: 9, tip: tipOf(brush) });
    expect(strokeCommand(brush, "eraser", "layer", "a", at, 9).erase).toBe(true);
    expect(strokeCommand({ ...brush, erase: false }, "eraser", "mask", "a", at, 9).erase).toBe(true);
    expect(strokeCommand({ ...brush, erase: false }, "brush", "mask", "a", at, 9).erase).toBe(false);
    expect(strokeCommand({ ...brush, erase: true }, "brush", "mask", "a", at, 9).erase).toBe(true);
  });
});

describe("the eraser tool", () => {
  beforeEach(() => useApp.setState({ tool: "move", brush: { ...DEFAULT_BRUSH } }));

  it("is a tool of its own that keeps the brush's tip", () => {
    useApp.getState().setBrush(pickTip("chalk"));
    useApp.getState().setTool("eraser");
    expect(useApp.getState().tool).toBe("eraser");
    expect(useApp.getState().brush.tipName).toBe("chalk");
  });
});

describe("the brush to start with", () => {
  it("paints pixels in white, not a mask", () => {
    expect(DEFAULT_BRUSH.on).toBe("layer");
    expect(DEFAULT_BRUSH.erase).toBe(false);
  });
});

describe("the shared colour pair", () => {
  it("X swaps the colours, on pixels; on a mask it flips hide and reveal", () => {
    expect(colourKey(brush, "x", false)).toEqual({ colour: "#0000ff", background: "#ff0000" });
    expect(colourKey({ ...brush, erase: false }, "x", true)).toEqual({ erase: true });
    expect(colourKey({ ...brush, erase: true }, "x", true)).toEqual({ erase: false });
  });

  it("D puts the colours back to white over black; on a mask it reveals", () => {
    expect(colourKey(brush, "d", false)).toEqual({ colour: DEFAULT_BRUSH.colour, background: DEFAULT_BRUSH.background });
    expect(colourKey({ ...brush, erase: true }, "d", true)).toEqual({ erase: false });
  });

  it("other keys are not colour keys", () => {
    expect(colourKey(brush, "b", false)).toBeNull();
  });

  it("the swatches show greys on a mask: the front is what a stroke does", () => {
    expect(swatchColours(brush, false)).toEqual(["#ff0000", "#0000ff"]);
    expect(swatchColours({ ...brush, erase: false }, true)).toEqual(["#ffffff", "#000000"]);
    expect(swatchColours({ ...brush, erase: true }, true)).toEqual(["#000000", "#ffffff"]);
  });

  it("brush, fill and gradient read the one pair (a stroke paints the front colour)", () => {
    expect(strokeCommand(brush, "brush", "layer", "a", [[0, 0]], 1).colour).toBe("#ff0000");
    expect(brushKey(brush, "x", false, false, "brush")).toEqual(colourKey(brush, "x", false));
  });
});
