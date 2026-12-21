// Scaling a text layer with the transform box moves the scale into its type.
import { beforeEach, describe, expect, it } from "vitest";
import type { TextLayer } from "../protocol";
import { setSender, useApp } from "../state/store";
import { TEXT_DEFAULTS } from "./model";
import { bakeTextScales, commitText, resetText, setText, startText, useTextEdit } from "./session";

const text = (id: string, extra: Partial<TextLayer> = {}): TextLayer =>
  ({ ...TEXT_DEFAULTS, id, name: id, named: false, kind: "text", visible: true, opacity: 1, blend: "normal", mask: null, target: false, clip: false, effects: [], transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, text: "Hi", ...extra }) as TextLayer;

let sent: any[] = [];
beforeEach(() => {
  sent = [];
  setSender((m) => sent.push(m));
  useApp.setState({ doc: { canvas: { width_px: 800, height_px: 600, dpi: 72, background: null }, layers: [text("a", { box: [100, 40] }), text("b")] }, lastSeq: 0, selectedId: "a", selectedIds: ["a"], transforming: false, transformEdit: null });
});
const layer = (id: string) => useApp.getState().doc!.layers.find((l) => l.id === id) as TextLayer;

describe("baking a text layer's scale", () => {
  it("moves the scale into size and box, under the gesture that scaled it", () => {
    useApp.getState().sendCmd({ op: "set_layer", id: "a", props: { transform: { scale_x: 2, scale_y: 2 } } }, "g1");
    bakeTextScales(["a", "b"], "g1");
    expect(layer("a")).toMatchObject({ size: 96, box: [200, 80], transform: { scale_x: 1, scale_y: 1 } });
    expect(layer("b").size).toBe(48); // not scaled: left alone
    expect(sent.slice(1).every((m) => m.gesture === "g1")).toBe(true);
  });

  it("bakes when the transform box is done with, not while it is open or after Esc", () => {
    const state = useApp.getState();
    state.setTransforming(true);
    const gesture = useApp.getState().transformEdit!.gesture;
    state.sendCmd({ op: "set_layer", id: "a", props: { transform: { scale_x: 0.5, scale_y: 0.5 } } }, gesture);
    expect(layer("a").size).toBe(48);
    useApp.getState().setTransforming(false);
    expect(layer("a")).toMatchObject({ size: 24, box: [50, 20], transform: { scale_x: 1, scale_y: 1 } });
    expect(sent[sent.length - 1].gesture).toBe(gesture);

    useApp.getState().setTransforming(true);
    const again = useApp.getState().transformEdit!.gesture;
    useApp.getState().sendCmd({ op: "set_layer", id: "a", props: { transform: { scale_x: 3, scale_y: 3 } } }, again);
    const before = sent.length;
    useApp.getState().cancelTransform();
    expect(layer("a")).toMatchObject({ size: 24, transform: { scale_x: 1, scale_y: 1 } });
    expect(sent.slice(before).some((m) => m.cmd.op === "set_text")).toBe(false);
  });
});

describe("new text and the reset", () => {
  it("starts a new text layer from the defaults, not from the last layer's settings", () => {
    setText("a", { size: 120, font: "Times", tracking: 50, caps: true });
    const id = startText({ tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, null);
    expect(layer(id)).toMatchObject({ size: TEXT_DEFAULTS.size, font: TEXT_DEFAULTS.font, tracking: 0, caps: false });
    commitText();
  });
  it("keeps settings made in the bar with no text selected for the next text", () => {
    useTextEdit.getState().setDefaults({ size: 30 });
    const id = startText({ tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, null);
    expect(layer(id).size).toBe(30);
    commitText();
    useTextEdit.setState({ defaults: {} });
  });
  it("puts every character setting of a layer back to the default, keeping its text, box and transform", () => {
    useApp.getState().sendCmd({ op: "set_layer", id: "a", props: { transform: { tx: 0.3, scale_x: 1.5, scale_y: 1.2 } } });
    setText("a", { size: 120, font: "Times", hscale: 2, bold: true, color: "#ff0000", leading: 200 });
    resetText("a");
    const { text: _t, box: _b, ...defaults } = TEXT_DEFAULTS;
    expect(layer("a")).toMatchObject({ ...defaults, text: "Hi", box: [100, 40], transform: { tx: 0.3, scale_x: 1.5, scale_y: 1.2 } });
  });
  it("with no text layer, the reset clears the settings kept for the next text", () => {
    useTextEdit.getState().setDefaults({ size: 30 });
    resetText(null);
    expect(useTextEdit.getState().defaults).toEqual({});
  });
  it("a text setting never touches the layer's transform", () => {
    useApp.getState().sendCmd({ op: "set_layer", id: "b", props: { transform: { scale_x: 1.7, scale_y: 1.6 } } });
    setText("b", { hscale: 1.5 });
    expect(layer("b").transform).toMatchObject({ scale_x: 1.7, scale_y: 1.6 });
  });
});
