// The canvas box's keys and the grid's: which open it, apply it and leave it, and that no other reaches the layers.
import { beforeEach, describe, expect, it } from "vitest";
import { afterTransform, leaveTransform, undo, useUi } from "../actions";
import { onShortcut } from "../input/shortcuts";
import type { Command } from "../protocol";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";
import { boxOpen, cancelBox, openBox, useCanvasBox } from "./state";

const press = (key: string, extra: object = {}) => onShortcut({ key, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented: false, preventDefault: () => {}, ...extra } as unknown as KeyboardEvent);
let sent: Command[] = [];
const app = () => useApp.getState();

beforeEach(() => {
  sent = [];
  setSender((m: any) => m.type === "cmd" && sent.push(m.cmd));
  useCanvasBox.setState({ rect: null, leaving: null, snap: false, held: false, grid: { box: "near", view: "off" } });
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selectedId: null, selectedIds: [], tool: "brush", transforming: false, transformEdit: null, selection: null });
  app().receive(stateMsg(doc(cppn("a"), cppn("b"))));
  sent = [];
});
const grown = () => {
  const rect = { ...useCanvasBox.getState().rect!, x: -30 };
  useCanvasBox.setState({ rect: { ...rect, w: rect.w + 30 } });
};

describe("the canvas box", () => {
  it("opens with Ctrl+Alt+C and is applied with Enter, as one command", () => {
    const { width_px, height_px } = app().doc!.canvas;
    press("c", { ctrlKey: true, altKey: true });
    expect(useCanvasBox.getState().rect).toEqual({ x: 0, y: 0, w: width_px, h: height_px });
    grown();
    expect(sent).toEqual([]);
    press("Enter");
    expect(sent).toEqual([{ op: "set_canvas", props: { width_px: width_px + 30, height_px }, layers: "keep", offset: [-30, 0] }]);
    expect(app().doc!.canvas.width_px).toBe(width_px); // shown once the engine has placed the layers with it
    expect(app().tool).toBe("brush");
  });

  it("sends nothing on Esc, on undo, or when nothing moved", () => {
    openBox();
    grown();
    press("Escape");
    openBox();
    grown();
    undo();
    openBox();
    press("Enter");
    expect(boxOpen()).toBe(false);
    expect(sent).toEqual([]);
  });

  it("keeps the other keys from the layers", () => {
    openBox();
    for (const key of ["Delete", "Backspace", "ArrowLeft", "x", "5", "["]) press(key);
    for (const key of ["d", "j", "e", "g", "x"]) press(key, { ctrlKey: true });
    expect(sent).toEqual([]);
    expect(boxOpen()).toBe(true);
  });

  it("asks before a tool, a save or an export leaves it", async () => {
    openBox();
    grown();
    press("v");
    expect(useUi.getState().confirm?.title).toBe("Apply the canvas size?");
    expect(app().tool).toBe("brush");
    useUi.getState().confirm!.resolve("other");
    await Promise.resolve();
    await Promise.resolve();
    expect([app().tool, boxOpen(), sent.length]).toEqual(["move", false, 0]);
    openBox();
    grown();
    let ran = false;
    afterTransform(() => (ran = true));
    useUi.getState().confirm!.resolve(false);
    expect(await leaveOr()).toBe(false);
    expect([ran, boxOpen()]).toEqual([false, true]);
  });

  it("closes when the canvas changes under it", () => {
    openBox();
    const now = app().doc!;
    useApp.setState({ doc: { ...now, layers: [...now.layers] } });
    expect(boxOpen()).toBe(true);
    useApp.setState({ doc: { ...now, canvas: { ...now.canvas, width_px: 77 } } });
    expect(boxOpen()).toBe(false);
    cancelBox();
  });
});

const leaveOr = async () => {
  const left = leaveTransform();
  useUi.getState().confirm!.resolve(false);
  return left;
};

describe("the view", () => {
  it("makes room to drag out into, and comes back unless it was changed", () => {
    useApp.setState({ viewSize: { width: 800, height: 600 }, needsFit: false, viewport: { cx: 0, cy: 0, zoom: 250 } });
    openBox();
    expect(app().viewport.zoom).toBeLessThan(170);
    cancelBox();
    expect(app().viewport.zoom).toBe(250);
    openBox();
    app().setViewport({ cx: 0.3, cy: 0, zoom: 90 });
    cancelBox();
    expect(app().viewport).toEqual({ cx: 0.3, cy: 0, zoom: 90 });
  });
});

describe("the grid", () => {
  it("goes round with Shift+G, in the box and out of it, each its own; G is still Fill", () => {
    const seen = () => useCanvasBox.getState().grid;
    const grid = (extra = {}) => press("G", { shiftKey: true, ...extra });
    grid();
    expect(seen()).toEqual({ box: "near", view: "near" });
    grid();
    grid();
    expect(seen().view).toBe("off");
    openBox();
    grid();
    expect(seen()).toEqual({ box: "all", view: "off" });
    grid({ repeat: true });
    cancelBox();
    press("g");
    expect(app().tool).toBe("fill");
    expect(seen()).toEqual({ box: "all", view: "off" });
  });
});
