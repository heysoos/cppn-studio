// The Eyedropper tool: it sets a paint colour live, remembers it on release, and Esc takes it back.
import { beforeEach, describe, expect, it } from "vitest";
import { TOOLS } from "../components/tools";
import { EYEDROPPER_CURSOR, toolCursor } from "../cursors";
import { onShortcut } from "../input/shortcuts";
import { changesColours } from "../state/brush";
import { setSender, useApp } from "../state/store";
import { paintDropper } from "./eyedropper";

const press = (key: string, more: object = {}) => ({ key, target: null, preventDefault() {}, ...more }) as unknown as KeyboardEvent;
const brush = () => useApp.getState().brush;
let sent: object[];

beforeEach(() => {
  sent = [];
  setSender((m) => sent.push(m));
  useApp.setState({ doc: { canvas: { width_px: 8, height_px: 6, dpi: 72, background: null }, layers: [] }, tool: "move", eyedropper: null, transforming: false, selection: null });
  useApp.getState().setBrush({ colour: "#ffffff", background: "#000000" });
});

describe("the Eyedropper tool", () => {
  it("sits after Fill, and I picks it", () => {
    const order = TOOLS.map((t) => t.tool);
    expect(order.indexOf("eyedropper")).toBe(order.indexOf("fill") + 1);
    expect(TOOLS.find((t) => t.tool === "eyedropper")!.keys).toMatch(/^`I`/);
    onShortcut(press("i"));
    expect(useApp.getState().tool).toBe("eyedropper");
    expect(toolCursor("eyedropper", false, true)).toBe(EYEDROPPER_CURSOR);
  });
  it("Ctrl+Shift+I still inverts a selection", () => {
    useApp.setState({ selection: { shape: "rect", box: [0, 0, 1, 1] } });
    onShortcut(press("I", { ctrlKey: true, shiftKey: true }));
    expect(useApp.getState().tool).toBe("move");
  });
  it("sets the foreground live, or the background, and sends nothing", () => {
    paintDropper("colour").pick("#112233", false);
    expect(brush()).toMatchObject({ colour: "#112233", background: "#000000" });
    paintDropper("background").pick("#445566", true);
    expect(brush()).toMatchObject({ colour: "#112233", background: "#445566" });
    expect(sent).toEqual([]);
  });
  it("the keys that change the paint colours are told apart, for the drag to hold back", () => {
    const changes = (key: string, more = {}) => changesColours({ key, ctrlKey: false, metaKey: false, ...more });
    expect(["x", "X", "d", "D"].every((k) => changes(k))).toBe(true);
    expect(["Escape", "b", "i", "Alt", "Shift", " "].some((k) => changes(k))).toBe(false);
    expect(changes("x", { ctrlKey: true })).toBe(false); // cut
  });
  it("Esc in the drag brings the old colour back", () => {
    const dropper = paintDropper("colour");
    dropper.pick("#112233", false);
    dropper.pick("#223344", false);
    dropper.cancel!();
    expect(brush().colour).toBe("#ffffff");
  });
});
