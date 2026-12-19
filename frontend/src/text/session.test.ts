// Scaling a text layer with the Scale tool or the transform box moves the scale into its type.
import { beforeEach, describe, expect, it } from "vitest";
import type { TextLayer } from "../protocol";
import { setSender, useApp } from "../state/store";
import { TEXT_DEFAULTS } from "./model";
import { bakeTextScales } from "./session";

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
