import { describe, expect, it } from "vitest";
import { PendingStrokes, drawsBlank } from "../render/strokes";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";

describe("brush strokes waiting for the engine", () => {
  // one pixel of full brush coverage, as the stroke canvas holds it (coverage in the red channel)
  const full = new Uint8ClampedArray([255, 255, 255, 255]);
  const spot = { x: 1, y: 0, width: 1, height: 1 };
  const hide = { mode: 1 as const, opacity: 1, value: 0, colour: [1, 1, 1] as [number, number, number] };
  const at = (p: PendingStrokes) => Array.from(p.over.subarray(4, 8));

  it("keeps an earlier stroke on screen when the next one is drawn", () => {
    const p = new PendingStrokes("a", "mask", 2, 1);
    p.bake(full, { x: 0, y: 0, width: 1, height: 1 }, hide, 1);
    p.bake(full, spot, hide, 2);
    expect(Array.from(p.over)).toEqual([0, 0, 0, 255, 0, 0, 0, 255]);
    expect(p.seq).toBe(2);
  });

  it("lets a later reveal undo an earlier hide in the same spot", () => {
    const p = new PendingStrokes("a", "mask", 2, 1);
    p.bake(full, spot, hide, 1);
    p.bake(full, spot, { ...hide, value: 1 }, 2);
    expect(at(p)).toEqual([255, 255, 255, 255]);
  });

  it("builds up soft strokes the way the engine does, one after the other", () => {
    const p = new PendingStrokes("a", "mask", 2, 1);
    p.bake(full, spot, { ...hide, opacity: 0.5 }, 1);
    p.bake(full, spot, { ...hide, opacity: 0.5 }, 2);
    expect(at(p)[3]).toBeGreaterThanOrEqual(190); // 1 - 0.5 * 0.5 = 0.75 hidden
    expect(at(p)[3]).toBeLessThanOrEqual(192);
  });

  it("erases paint that is still waiting, and the pixels under it", () => {
    const p = new PendingStrokes("a", "layer", 2, 1);
    p.bake(full, spot, { mode: 2, opacity: 1, value: 1, colour: [1, 0, 0] }, 1);
    expect(at(p)).toEqual([255, 0, 0, 255]);
    p.bake(full, spot, { mode: 3, opacity: 1, value: 0, colour: [1, 0, 0] }, 2);
    expect(at(p)[3]).toBe(0);
    expect(p.cut[1]).toBe(255);
    expect(p.cut[0]).toBe(0);
  });

  it("gives way only to the engine's picture that holds every stroke", () => {
    const p = new PendingStrokes("a", "mask", 2, 1);
    p.bake(full, spot, hide, 4);
    p.bake(full, spot, hide, 5);
    expect(p.confirmedBy("k4", 4, "k4")).toBe(false); // the picture after the first stroke only
    expect(p.confirmedBy("k4", 5, "k5")).toBe(false); // an older picture, though the engine has both strokes
    expect(p.confirmedBy("k5", 5, "k5")).toBe(true);
  });

  it("records what the engine has answered, so waiting strokes know when they are in", () => {
    setSender(() => {});
    useApp.setState({ doc: null, lastSeq: 0, lastAck: 0 });
    useApp.getState().receive(stateMsg(doc(cppn("a"))));
    useApp.getState().sendCmd({ op: "set_layer", id: "a", props: { opacity: 0.5 } });
    expect(useApp.getState().lastAck).toBe(0);
    useApp.getState().receive({ ...stateMsg(doc(cppn("a"))), ack: 1 });
    expect(useApp.getState().lastAck).toBe(1);
    useApp.getState().sendCmd({ op: "set_layer", id: "a", props: { opacity: 0.2 } });
    useApp.getState().receive({ type: "error", message: "no", ack: 2 }); // a refused edit is answered too
    expect(useApp.getState().lastAck).toBe(2);
  });
});

describe("strokes the engine will never draw", () => {
  const full = new Uint8ClampedArray([255, 255, 255, 255]);
  const hide = { mode: 1 as const, opacity: 1, value: 0, colour: [1, 1, 1] as [number, number, number] };
  const waiting = () => {
    const p = new PendingStrokes("a", "mask", 1, 1);
    p.bake(full, { x: 0, y: 0, width: 1, height: 1 }, hide, 3);
    return p;
  };

  it("keeps waiting while the engine has not answered, or a new picture is due", () => {
    expect(waiting().nothingComing(2, "k0", "k0")).toBe(false); // not answered yet
    expect(waiting().nothingComing(3, "k1", "k0")).toBe(false); // answered: the mask changed, its picture is coming
  });

  it("lets go when the stroke was undone or refused, since the picture on screen is already the right one", () => {
    expect(waiting().nothingComing(3, "k0", "k0")).toBe(true);
    expect(waiting().nothingComing(3, null, undefined)).toBe(true); // undone back to no mask at all
  });
});

describe("a stroke on a layer the engine has not drawn yet", () => {
  const waiting = (layer: string, kind: "mask" | "layer") => new PendingStrokes(layer, kind, 1, 1);
  it("is drawn on clear pixels: a new paint layer shows its first stroke from the first dab", () => {
    expect(drawsBlank("p", { layer: "p", mode: 2 }, null)).toBe(true);
    expect(drawsBlank("p", { layer: "p", mode: 3 }, null)).toBe(true);
    expect(drawsBlank("p", null, waiting("p", "layer"))).toBe(true);
  });
  it("is not needed for other layers, or for mask strokes (the layer's own picture is what shows)", () => {
    expect(drawsBlank("q", { layer: "p", mode: 2 }, waiting("p", "layer"))).toBe(false);
    expect(drawsBlank("p", { layer: "p", mode: 1 }, waiting("p", "mask"))).toBe(false);
    expect(drawsBlank("p", null, null)).toBe(false);
  });
});
