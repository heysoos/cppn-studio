// Quick mask: what turning it on and off does to the tool, the brush and the selection.
import { beforeEach, describe, expect, it } from "vitest";
import { invertSelected, toggleQuick } from "../actions";
import { onShortcut } from "../input/shortcuts";
import { setCover } from "../render/covers";
import { stillWaiting } from "../render/quickMask";
import { cppn, doc, stateMsg } from "../testDocs";
import { DEFAULT_BRUSH, pickTip, type Brush } from "./brush";
import { quickErases, WEAK } from "./quick";
import { dropHeld } from "./selecting";
import type { Selection } from "./selection";
import { setSender, useApp } from "./store";

const LEFT: Selection = { shape: "rect", box: [-1, -1, 0, 1] };
const SPATTER: Brush = { ...DEFAULT_BRUSH, ...pickTip("spatter"), size: 0.7, colour: "#ff0000", erase: true, on: "mask" };
let sent: any[] = [];
const app = () => useApp.getState();
const press = (key: string, extra = {}) => onShortcut({ key, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, preventDefault() {}, ...extra } as any);
const receive = (selection: Selection | null, layers = [cppn("a"), cppn("b")]) => app().receive({ ...stateMsg({ ...doc(...layers), selection }), ack: app().lastSeq } as any);

beforeEach(() => {
  sent = [];
  dropHeld();
  setSender((m) => sent.push(m));
  useApp.setState({ doc: null, lastSeq: 0, lastAck: 0, selecting: 0, selectedId: null, selectedIds: [], selection: null, lastSelection: null, quick: null, tool: "move", transforming: false, transformEdit: null, brush: SPATTER, message: null });
  receive(LEFT);
});

describe("Quick mask", () => {
  it("Q paints the selection with the brush, adding, with a tip a mask has; Q gives the tool and the brush back", () => {
    press("q");
    expect(app().quick).toBeTruthy();
    expect(app().tool).toBe("brush");
    expect(app().brush).toMatchObject({ erase: false, tipName: "hard", size: 0.7 });
    app().setBrush({ size: 0.1, opacity: 0.2 });
    press("q");
    expect(app().quick).toBeNull();
    expect(app().tool).toBe("move");
    expect(app().brush).toEqual(SPATTER);
    expect(sent).toEqual([]); // the strokes made the selection: leaving makes no step
  });

  it("keeps the eraser and fill, and begins with the brush from any other tool", () => {
    for (const [tool, then] of [["eraser", "eraser"], ["fill", "fill"], ["marquee", "brush"], ["hand", "brush"], ["text", "brush"]] as const) {
      useApp.setState({ tool });
      toggleQuick();
      expect(app().tool).toBe(then);
      press("Enter");
      expect(app().tool).toBe(tool);
    }
  });

  it("another tool ends it and is then the tool; those that work on the mask do not end it", () => {
    toggleQuick();
    for (const tool of ["eraser", "fill", "marquee", "hand", "brush"] as const) {
      app().setTool(tool);
      expect(app().quick).toBeTruthy();
    }
    app().setTool("text");
    expect(app().quick).toBeNull();
    expect(app().tool).toBe("text");
    expect(app().brush).toEqual(SPATTER);
  });

  it("Esc puts the selection back, also when only the engine knows it changed", () => {
    toggleQuick();
    press("Escape");
    expect(sent).toEqual([]);
    toggleQuick();
    app().sendCmd({ op: "paint", on: "selection", points: [[0, 0]], size: 0.1, opacity: 1, erase: false });
    useApp.setState({ lastAck: app().lastSeq }); // answered, with its picture there
    app().setSelection(null, "Deselect");
    press("Escape");
    expect(sent.at(-1).cmd).toEqual({ op: "set_selection", selection: LEFT, label: "Cancel quick mask" });
    expect(app().selection).toEqual(LEFT);
  });

  it("X switches between adding and subtracting, D adds, and the eraser subtracts", () => {
    toggleQuick();
    press("x");
    expect(quickErases(app())).toBe(true);
    press("d");
    expect(quickErases(app())).toBe(false);
    press("e");
    expect(quickErases(app())).toBe(true);
    press("x"); // adding with the eraser is painting with the brush
    expect([quickErases(app()), app().tool]).toEqual([false, "brush"]);
    expect(app().brush.colour).toBe("#ff0000"); // the paint colours are left alone
  });

  it("Delete empties the mask, not the layer; nothing selected inverts to everything", () => {
    toggleQuick();
    press("Delete");
    expect(sent.map((m) => m.cmd.op)).toEqual(["set_selection"]);
    expect(app().selection).toBeNull();
    invertSelected();
    expect(app().selection).toEqual({ shape: "rect", box: [-1.5, -1, 1.5, 1] });
    expect(sent.at(-1).cmd.label).toBe("Invert selection");
  });

  it("picking another layer or beginning a transform ends it", () => {
    toggleQuick();
    app().select("a");
    expect(app().quick).toBeNull();
    app().setTool("fill");
    toggleQuick();
    app().setTransforming(true);
    expect(app().quick).toBeNull();
    expect(app().tool).toBe("move");
    app().setTransforming(false);
    expect(app().tool).toBe("fill");
  });

  it("a selection too weak for an outline says so on leaving", () => {
    setCover("weak", { levels: [], width: 4, height: 4, strongest: 0.3 });
    toggleQuick();
    receive({ shape: "pixels", asset: "weak", box: [0, 0, 1, 1] });
    expect(app().message).toBeNull();
    toggleQuick();
    expect(app().message?.text).toBe(WEAK);
  });
});

describe("strokes waiting for the engine's selection", () => {
  const waiting = [{ seq: 4 }, { seq: 5 }];
  it("go once the selection with them is here, and all of them when an edit here replaced the selection", () => {
    expect(stillWaiting(waiting, true, 4, 3)).toEqual([{ seq: 5 }]);
    expect(stillWaiting(waiting, false, 3, 3)).toEqual(waiting);
    expect(stillWaiting(waiting, true, 3, 3)).toEqual([]);
    expect(stillWaiting(waiting, false, 5, 3)).toEqual([]); // refused, or it changed nothing
  });
});
