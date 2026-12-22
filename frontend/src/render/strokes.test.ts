import { describe, expect, it } from "vitest";
import { ahead, answered, holdsAll, trimmed, type Marked } from "../render/strokes";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";

interface R extends Marked<R> {
  key: string;
  name: string;
}
const engine: R = { key: "k0", name: "engine" };
const one: R = { key: "k0", name: "one", seq: 4, base: { ...engine, stands: "k0" } };
const two: R = { key: "k0", name: "two", seq: 5, base: { ...one, stands: "k1" } };

describe("a raster with strokes the engine has not drawn", () => {
  it("is ahead of the engine; one from the engine is not", () => {
    expect([ahead(engine), ahead(one), ahead(undefined)]).toEqual([false, true, false]);
  });

  it("gives way only to the engine's picture that holds every stroke", () => {
    expect(holdsAll(5, "k4", 4, "k4")).toBe(false); // the picture after the first stroke only
    expect(holdsAll(5, "k4", 5, "k5")).toBe(false); // an older picture, though the engine has both strokes
    expect(holdsAll(5, "k5", 5, "k5")).toBe(true);
    expect(holdsAll(undefined, "any", 0, "k5")).toBe(true); // nothing to wait for
  });

  it("stays while the engine has not answered, and while its picture is on the way", () => {
    expect(answered(one, 3, "k0")).toBe(one);
    const waiting = answered(one, 4, "k1")!;
    expect([waiting.name, waiting.stands]).toEqual(["one", "k1"]);
    expect(answered(waiting, 4, "k1")).toBe(waiting);
  });

  it("goes back to what it was when the stroke was undone or refused", () => {
    expect(answered(one, 4, "k0")!.name).toBe("engine");
    expect(answered({ ...one, base: undefined }, 4, null)).toBeNull(); // the first stroke on a mask: no mask at all
  });

  it("goes back one stroke of two, or both", () => {
    expect(answered(two, 6, "k1")!.name).toBe("one");
    expect(answered(two, 6, "k0")!.name).toBe("engine");
  });

  it("keeps only the last few steps back", () => {
    let top = engine;
    for (let i = 1; i < 9; i++) top = { key: "k0", name: `${i}`, seq: i, base: trimmed(top) };
    const names = [];
    for (let r: R | undefined = top; r; r = r.base) names.push(r.name);
    expect(names).toEqual(["8", "7", "6", "5"]);
  });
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
