import { describe, expect, it } from "vitest";
import { snapAngle, combineSelection, dragMode, followLayer, marqueeResult, marqueeOutlines, marqueeLabel, sameSelection, fillCommand, invertSelection, moveSelection, selectionAfterDoc, selectionBounds, selectionFromDrag, selectionHas, type FillSettings } from "./selection";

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
  it("the engine's copy of a selection is the same selection: corners in order, no empty extras", () => {
    const ours = { box: [0, 0.5, -1, -1] as [number, number, number, number], shape: "rect" as const, invert: false, more: [] };
    expect(sameSelection(ours, { shape: "rect", box: [-1, -1, 0, 0.5] })).toBe(true);
    expect(sameSelection(ours, { shape: "rect", box: [-1, -1, 0, 0.5], invert: true })).toBe(false);
    expect(sameSelection(null, null)).toBe(true);
    expect(sameSelection(left, null)).toBe(false);
  });
  it("names each drag's undo step", () => {
    expect(marqueeLabel("new", left)).toBe("New selection");
    expect(marqueeLabel("new", null)).toBe("Deselect");
    expect(marqueeLabel("add", left)).toBe("Add to selection");
    expect(marqueeLabel("subtract", null)).toBe("Subtract from selection");
    expect(marqueeLabel("move", left)).toBe("Move selection");
  });
  it("while dragging, adding and subtracting show the box being dragged as well as what it makes", () => {
    const box = { shape: "rect", box: [0, 0, 0.5, 0.5] };
    const sub = marqueeOutlines("subtract", left, [0, 0], [0.5, 0.5], "rect", false, true);
    expect(sub).toEqual([marqueeResult("subtract", left, [0, 0], [0.5, 0.5], "rect", false, true), box]);
    const add = marqueeOutlines("add", left, [0, 0], [0.5, 0.5], "rect", true, false);
    expect(add).toEqual([marqueeResult("add", left, [0, 0], [0.5, 0.5], "rect", true, false), box]);
    // a new one and a move are their own box; a click with no drag shows only what was there
    expect(marqueeOutlines("new", left, [0, 0], [0.5, 0.5], "rect", false, false)).toEqual([box]);
    expect(marqueeOutlines("move", left, [-0.5, 0], [0, 0], "rect", false, false)).toHaveLength(1);
    expect(marqueeOutlines("subtract", left, [0, 0], [0, 0], "rect", false, true)).toEqual([left]);
  });
});

describe("a selection made of pixels", () => {
  const picture = { shape: "pixels" as const, asset: "aa", box: [0, 0, 1, 1] as [number, number, number, number] };
  const rect = { shape: "rect" as const, box: [-1, -1, 0.5, 0.5] as [number, number, number, number] };
  it("keeps its picture when added, subtracted, moved, turned and inverted", () => {
    expect(combineSelection(rect, picture, "add")!.more).toEqual([{ ...picture, op: "add" }]);
    expect(combineSelection(picture, rect, "subtract")).toEqual({ ...picture, more: [{ ...rect, op: "subtract" }] });
    expect(moveSelection(picture, 1, 0)).toEqual({ ...picture, box: [1, 0, 2, 1] });
    expect(invertSelection(picture)).toEqual({ ...picture, invert: true });
  });
  it("is not the same as another picture in the same place", () => {
    expect(sameSelection(picture, { ...picture, asset: "bb" })).toBe(false);
    expect(sameSelection(picture, { ...picture })).toBe(true);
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

describe("a selection follows its layer's pixels", () => {
  const box = { shape: "rect" as const, box: [-0.2, -0.1, 0.2, 0.1] as [number, number, number, number] };
  const T = (patch: Partial<{ tx: number; ty: number; rotation: number; scale_x: number; scale_y: number }>) => ({ tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1, ...patch });

  it("moved and scaled: still a box, moved and scaled with the layer", () => {
    const moved = followLayer(box, T({}), T({ tx: 0.5, scale_x: 2, scale_y: 2 }));
    expect(moved.box.map((v) => +v.toFixed(6))).toEqual([0.1, -0.2, 0.9, 0.2]);
    expect(moved.matrix).toBeUndefined();
  });

  it("turned: the shape turns with it, and holds what the layer's pixels now cover", () => {
    const turned = followLayer(box, T({ tx: 0.1 }), T({ tx: 0.1, rotation: Math.PI / 2 }));
    // the box reached 0.3 left of the layer's origin; after a quarter turn it reaches 0.3 above it
    expect(selectionHas(turned, [0.1, -0.25])).toBe(true);
    expect(selectionHas(turned, [-0.15, 0])).toBe(false);
    expect(selectionHas(box, [-0.15, 0])).toBe(true);
  });

  it("every shape follows, added and subtracted", () => {
    const sel = { ...box, more: [{ shape: "ellipse" as const, box: [0.3, 0.3, 0.5, 0.5] as [number, number, number, number], op: "add" as const }] };
    const moved = followLayer(sel, T({}), T({ tx: 1 }));
    expect(moved.more![0].box).toEqual([1.3, 0.3, 1.5, 0.5]);
  });

  it("follows a transform made to the selected layer, and back on undo; not a redraw of its pixels", () => {
    const layer = (transform: ReturnType<typeof T>, asset = "a") => ({ id: "p", kind: "pixels", asset, transform }) as any;
    const docOf = (l: any) => ({ canvas: { width_px: 100, height_px: 100 }, layers: [l] }) as any;
    const before = docOf(layer(T({})));
    const after = docOf(layer(T({ tx: 0.5 })));
    const moved = selectionAfterDoc(box, before, after, "p");
    expect(moved!.box[0]).toBeCloseTo(0.3);
    expect(selectionAfterDoc(moved, after, before, "p")!.box[0]).toBeCloseTo(-0.2); // undone
    // a clear on a moved layer draws the move into its pixels: the transform goes back, the pixels stay
    expect(selectionAfterDoc(box, after, docOf(layer(T({}), "b")), "p")).toBe(box);
    expect(selectionAfterDoc(box, before, after, "other")).toBe(box);
  });
});

describe("selectionBounds", () => {
  it("is the box the added shapes lie in, turned ones included; none when inverted", () => {
    const sel = { shape: "rect" as const, box: [-1, -1, 0, 1] as [number, number, number, number], more: [{ shape: "ellipse" as const, box: [0.5, 0, 0.7, 0.2] as [number, number, number, number], op: "add" as const }, { shape: "rect" as const, box: [2, 2, 3, 3] as [number, number, number, number], op: "subtract" as const }] };
    expect(selectionBounds(sel)).toEqual([-1, -1, 0.7, 1]);
    const turned = { ...sel, more: undefined, matrix: [0, 1, -1, 0, 0, 0] as [number, number, number, number, number, number] };
    expect(selectionBounds(turned)!.map((v) => +v.toFixed(9) + 0)).toEqual([-1, -1, 1, 0]);
    expect(selectionBounds({ ...sel, invert: true })).toBeNull();
  });
});
