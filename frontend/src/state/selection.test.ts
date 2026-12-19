import { describe, expect, it } from "vitest";
import { snapAngle, combineSelection, dragMode, marqueeResult, fillCommand, invertSelection, moveSelection, selectionFromDrag, selectionHas, type FillSettings } from "./selection";

describe("marquee", () => {
  it("spans the drag, any way round", () => {
    expect(selectionFromDrag([0.5, 0.4], [-0.5, -0.2], "rect", false, false)).toEqual({ shape: "rect", box: [-0.5, -0.2, 0.5, 0.4] });
  });

  it("Shift makes it square, Alt draws it from the centre out", () => {
    expect(selectionFromDrag([0, 0], [0.4, 0.2], "ellipse", true, false)).toEqual({ shape: "ellipse", box: [0, 0, 0.4, 0.4] });
    expect(selectionFromDrag([0, 0], [0.4, 0.2], "rect", false, true)).toEqual({ shape: "rect", box: [-0.4, -0.2, 0.4, 0.2] });
  });

  it("a click with no drag selects nothing", () => {
    expect(selectionFromDrag([0.1, 0.1], [0.1, 0.1001], "rect", false, false)).toBeNull();
  });
});

describe("selections built from several shapes", () => {
  const left = { shape: "rect" as const, box: [-1, -1, 0, 1] as [number, number, number, number] };
  const dot = { shape: "ellipse" as const, box: [-0.5, -0.5, 0.5, 0.5] as [number, number, number, number] };
  it("a new shape replaces, add and subtract stack up in order", () => {
    expect(combineSelection(left, dot, "new")).toEqual(dot);
    expect(combineSelection(null, dot, "add")).toEqual(dot);
    const both = combineSelection(combineSelection(left, dot, "add"), dot, "subtract");
    expect(both).toEqual({ ...left, more: [{ ...dot, op: "add" }, { ...dot, op: "subtract" }] });
    expect(combineSelection(null, dot, "subtract")).toBeNull();
  });
  it("knows what it holds, inverted or moved", () => {
    const sel = combineSelection(left, dot, "subtract")!;
    expect(selectionHas(sel, [-0.8, 0])).toBe(true);
    expect(selectionHas(sel, [-0.2, 0])).toBe(false);
    expect(selectionHas(sel, [0.6, 0])).toBe(false);
    expect(selectionHas(invertSelection(sel), [0.6, 0])).toBe(true);
    expect(invertSelection(invertSelection(sel))).toEqual(sel);
    const moved = moveSelection(sel, 1, 0);
    expect(moved.box).toEqual([0, -1, 1, 1]);
    expect(moved.more![0].box).toEqual([0.5, -0.5, 1.5, 0.5]);
  });
  it("Shift adds, Alt subtracts, a plain drag inside moves; with nothing selected they shape the drag", () => {
    expect(dragMode(left, [-0.5, 0], false, false, "new")).toBe("move");
    expect(dragMode(left, [0.5, 0], false, false, "new")).toBe("new");
    expect(dragMode(left, [-0.5, 0], true, false, "new")).toBe("add");
    expect(dragMode(left, [0.5, 0], false, true, "new")).toBe("subtract");
    expect(dragMode(left, [0.5, 0], false, false, "add")).toBe("add");
    expect(dragMode(null, [0, 0], true, true, "new")).toBe("new");
  });
  it("a drag's result: moved, replaced, added to; a click keeps what an add started from and drops a new one", () => {
    expect(marqueeResult("move", left, [-0.5, 0], [0, 0], "rect", false, false)!.box).toEqual([-0.5, -1, 0.5, 1]);
    expect(marqueeResult("new", left, [0, 0], [0.5, 0.5], "rect", false, false)).toEqual({ shape: "rect", box: [0, 0, 0.5, 0.5] });
    expect(marqueeResult("add", left, [0, 0], [0.5, 0.5], "rect", true, false)!.more).toEqual([{ shape: "rect", box: [0, 0, 0.5, 0.5], op: "add" }]);
    expect(marqueeResult("add", left, [0, 0], [0, 0], "rect", false, false)).toEqual(left);
    expect(marqueeResult("new", left, [0, 0], [0, 0], "rect", false, false)).toBeNull();
  });
});

describe("fill", () => {
  const fill: FillSettings = { mode: "linear", opacity: 0.5, stops: null };
  it("a click fills with the colour, a drag lays the gradient from the first colour to the second", () => {
    const click = fillCommand("a", "layer", fill, "#ff0000", "#0000ff", [0, 0], [0, 0.001], null);
    expect(click).toEqual({ op: "fill", id: "a", on: "layer", colour: "#ff0000", opacity: 0.5 });
    const drag = fillCommand("a", "mask", fill, "#ff0000", "#0000ff", [0, 0], [1, 0], { shape: "rect", box: [0, 0, 1, 1] });
    expect(drag).toEqual({
      op: "fill", id: "a", on: "mask", opacity: 0.5, selection: { shape: "rect", box: [0, 0, 1, 1] },
      gradient: { kind: "linear", from: [0, 0], to: [1, 0], stops: [[0, "#ff0000"], [1, "#0000ff"]] },
    });
  });

  it("a gradient takes the stops the user made, in place of foreground to background", () => {
    const stops: [number, string][] = [[0, "#ff0000"], [0.5, "#00ff00"], [1, "#0000ff"]];
    const drag = fillCommand("a", "layer", { ...fill, stops }, "#111111", "#222222", [0, 0], [1, 0], null);
    expect(drag).toMatchObject({ gradient: { stops } });
  });

  it("on a mask the stops are ignored: it fades Reveal to Hide", () => {
    const stops: [number, string][] = [[0, "#ff0000"], [1, "#0000ff"]];
    expect(fillCommand("a", "mask", { ...fill, stops }, "#ffffff", "#000000", [0, 0], [1, 0], null)).toMatchObject({ gradient: { stops: [[0, "#ffffff"], [1, "#000000"]] } });
  });

  it("without stops it is foreground to background, so X and D still matter", () => {
    expect(fillCommand("a", "layer", { ...fill, stops: null }, "#111111", "#222222", [0, 0], [1, 0], null)).toMatchObject({ gradient: { stops: [[0, "#111111"], [1, "#222222"]] } });
  });

  it("in Colour mode a drag still fills with one colour", () => {
    expect(fillCommand("a", "layer", { mode: "colour", opacity: 1, stops: null }, "#ff0000", "#0000ff", [0, 0], [1, 0], null)).toMatchObject({ colour: "#ff0000" });
  });
});

describe("snapAngle", () => {
  it("snaps a gradient drag to 15 degree steps, keeping its length", () => {
    const [x, y] = snapAngle([0, 0], [1, 0.1]);
    expect(y).toBeCloseTo(0);
    expect(x).toBeCloseTo(Math.hypot(1, 0.1));
    const [a, b] = snapAngle([1, 1], [2, 1.9]);
    expect(b - 1).toBeCloseTo(a - 1);
  });
});

describe("combining with an inverted selection", () => {
  const box = { shape: "rect" as const, box: [0, 0, 10, 10] as [number, number, number, number] };
  const hole = { shape: "rect" as const, box: [20, 20, 30, 30] as [number, number, number, number] };
  it("adding selects the new area, subtracting leaves it out", () => {
    const inv = invertSelection(box);
    const added = combineSelection(inv, hole, "add")!;
    expect(selectionHas(added, [25, 25])).toBe(true);
    expect(selectionHas(added, [5, 5])).toBe(false);
    const taken = combineSelection(inv, hole, "subtract")!;
    expect(selectionHas(taken, [25, 25])).toBe(false);
    expect(selectionHas(taken, [50, 50])).toBe(true);
  });
  it("stops at the engine's 64 shapes", () => {
    let sel = box as ReturnType<typeof combineSelection>;
    for (let i = 0; i < 70; i++) sel = combineSelection(sel, hole, "add");
    expect(sel!.more!.length).toBe(64);
  });
});
