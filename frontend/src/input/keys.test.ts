import { describe, expect, it } from "vitest";
import { heldKeys, isTextEntry, keepsArrowKeys, noSpaces } from "../input/keys";

describe("keys", () => {
  it("leaves typing keys to text fields and arrow keys to sliders", () => {
    expect(isTextEntry({ tag: "INPUT", type: "text" })).toBe(true);
    expect(isTextEntry({ tag: "TEXTAREA" })).toBe(true);
    expect(isTextEntry({ tag: "DIV", editable: true })).toBe(true);
    expect(isTextEntry({ tag: "INPUT", type: "range" })).toBe(false);
    expect(isTextEntry({ tag: "BUTTON" })).toBe(false);
    expect(keepsArrowKeys({ tag: "INPUT", type: "range" })).toBe(true);
    expect(keepsArrowKeys({ tag: "SELECT" })).toBe(true);
    expect(keepsArrowKeys({ tag: "BUTTON" })).toBe(false);
  });
});

describe("Space over the canvas", () => {
  it("is no use to a number field, but is typed in any other", () => {
    expect(noSpaces({ tag: "INPUT", type: "text", inputMode: "decimal" })).toBe(true);
    expect(noSpaces({ tag: "INPUT", type: "text" })).toBe(false);
    expect(noSpaces({ tag: "TEXTAREA" })).toBe(false);
    expect(noSpaces({ tag: "BUTTON" })).toBe(false);
  });
});

describe("a key held as a window closes", () => {
  const press = (win: EventTarget, type: string, key: string) => {
    const e = Object.assign(new Event(type, { cancelable: true }), { key });
    win.dispatchEvent(e);
    return e.defaultPrevented;
  };
  it("does nothing behind it until it is let go", () => {
    const win = new EventTarget();
    const held = heldKeys(win);
    let heard = 0;
    win.addEventListener("keydown", () => heard++, true);
    press(win, "keydown", "Enter");
    held.mute();
    expect(press(win, "keydown", "Enter")).toBe(true);
    press(win, "keydown", "a"); // another key is heard
    expect(heard).toBe(2);
    press(win, "keyup", "Enter");
    press(win, "keydown", "Enter");
    expect(heard).toBe(3);
  });
  it("mutes nothing when none is held, and forgets when the window loses focus", () => {
    const win = new EventTarget();
    const held = heldKeys(win);
    let heard = 0;
    win.addEventListener("keydown", () => heard++, true);
    held.mute();
    press(win, "keydown", "Escape");
    held.mute();
    win.dispatchEvent(new Event("blur"));
    press(win, "keydown", "Escape");
    expect(heard).toBe(2);
  });
});
