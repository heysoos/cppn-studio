import { afterEach, describe, expect, it } from "vitest";
import { cancelBox, useCanvasBox } from "./canvasBox/state";
import { modeHelp } from "./modeHelp";

const keysOf = (transforming: boolean) => modeHelp(transforming, useCanvasBox.getState())?.keys ?? "";

describe("the help bar while something is being transformed", () => {
  afterEach(cancelBox);

  it("has nothing of its own otherwise", () => expect(modeHelp(false, useCanvasBox.getState())).toBeNull());

  it("gives the canvas box's keys, until it is applied", () => {
    useCanvasBox.setState({ rect: { x: 0, y: 0, w: 10, h: 10 }, leaving: null });
    for (const key of ["Shift", "Alt", "Ctrl", "Shift+G", "Enter", "Esc"]) expect(keysOf(false)).toContain(`\`${key}\``);
    useCanvasBox.setState({ leaving: 3 });
    expect(modeHelp(false, useCanvasBox.getState())).toBeNull();
  });

  it("gives the layer transform's keys, which do not snap", () => {
    for (const key of ["Shift", "Alt", "Enter", "Esc"]) expect(keysOf(true)).toContain(`\`${key}\``);
    expect(keysOf(true)).not.toContain("Ctrl");
  });
});
