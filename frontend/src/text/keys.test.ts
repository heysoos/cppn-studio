import { describe, expect, it } from "vitest";
import { keyForArmedPicker, textKey, typeOwns } from "./keys";
import { layout, type Metrics } from "./layout";

const metrics: Metrics = { upm: 1000, ascender: 800, descender: -200, lineGap: 0, capHeight: 700, xHeight: 500, missing: 500, advances: {}, kern: [] };
const lay = (text: string, box: [number, number] | null = null) => layout(text, metrics, 72, { size: 10, box });
const none = { shift: false, mod: false };
const key = (k: string, text: string, at: number | [number, number], mods = none, box: [number, number] | null = null) => {
  const sel = typeof at === "number" ? { anchor: at, focus: at } : { anchor: at[0], focus: at[1] };
  return textKey(k, mods, text, sel, lay(text, box), null);
};

describe("text keys", () => {
  it("move the caret by characters and words", () => {
    expect(key("ArrowLeft", "hello world", 3)).toMatchObject({ sel: { anchor: 2, focus: 2 } });
    expect(key("ArrowRight", "hello world", 3, { shift: false, mod: true })).toMatchObject({ sel: { anchor: 5, focus: 5 } });
    expect(key("ArrowLeft", "hello world", 0)).toMatchObject({ sel: { anchor: 0, focus: 0 } });
  });
  it("collapse a selection to its side", () => {
    expect(key("ArrowLeft", "hello", [1, 4])).toMatchObject({ sel: { anchor: 1, focus: 1 } });
    expect(key("ArrowRight", "hello", [4, 1])).toMatchObject({ sel: { anchor: 4, focus: 4 } });
  });
  it("extend with Shift", () => {
    expect(key("ArrowRight", "hello", 1, { shift: true, mod: false })).toMatchObject({ sel: { anchor: 1, focus: 2 } });
    expect(key("End", "hello\nworld", 1, { shift: true, mod: false })).toMatchObject({ sel: { anchor: 1, focus: 5 } });
  });
  it("go up and down lines, aiming where the caret was", () => {
    const down = key("ArrowDown", "hello\nworld", 2);
    expect(down).toMatchObject({ sel: { anchor: 8, focus: 8 } });
    expect(key("ArrowUp", "hello\nworld", 8)).toMatchObject({ sel: { anchor: 2, focus: 2 } });
  });
  it("Home, End, and Ctrl for the whole text", () => {
    expect(key("Home", "ab\ncd", 4)).toMatchObject({ sel: { anchor: 3, focus: 3 } });
    expect(key("End", "ab\ncd", 0, { shift: false, mod: true })).toMatchObject({ sel: { anchor: 5, focus: 5 } });
  });
  it("delete characters, words and selections", () => {
    expect(key("Backspace", "hello", 5)).toMatchObject({ text: "hell", sel: { anchor: 4, focus: 4 } });
    expect(key("Delete", "hello", 0)).toMatchObject({ text: "ello" });
    expect(key("Backspace", "one two", 7, { shift: false, mod: true })).toMatchObject({ text: "one " });
    expect(key("Delete", "hello", [1, 3])).toMatchObject({ text: "hlo", sel: { anchor: 1, focus: 1 } });
  });
  it("Enter breaks the line; Ctrl+Enter and Escape end the edit", () => {
    expect(key("Enter", "ab", 1)).toMatchObject({ text: "a\nb", sel: { anchor: 2, focus: 2 } });
    expect(key("Enter", "ab", 1, { shift: false, mod: true })).toEqual({ end: "commit" });
    expect(key("Escape", "ab", 1)).toEqual({ end: "commit" });
  });
  it("Ctrl+A selects everything; Ctrl+Z ends the edit and undoes", () => {
    expect(key("a", "hello", 2, { shift: false, mod: true })).toMatchObject({ sel: { anchor: 0, focus: 5 } });
    expect(key("z", "hello", 2, { shift: false, mod: true })).toEqual({ end: "undo" });
  });
  it("leaves characters to the input", () => {
    expect(key("x", "hello", 2)).toBeNull();
  });
});

describe("type tool pointer", () => {
  const at = (inside: boolean) => ({ closest: (q: string) => (inside && q.includes(".text-overlay") ? {} : null) });
  it("keeps the canvas's own drags off the type overlay", () => {
    expect(typeOwns(at(true))).toBe(true);
    expect(typeOwns(at(false))).toBe(false);
    expect(typeOwns(null)).toBe(false);
  });
});

describe("keys while typing, with a picker armed", () => {
  it("leave the arrows to an armed picker (the font button, a select), like the blend-mode control", () => {
    expect(keyForArmedPicker({ tag: "BUTTON", role: "combobox" }, "ArrowDown")).toBe(true);
    expect(keyForArmedPicker({ tag: "SELECT" }, "ArrowUp")).toBe(true);
  });
  it("send every other key, and arrows from other controls, to the text", () => {
    expect(keyForArmedPicker({ tag: "BUTTON", role: "combobox" }, "a")).toBe(false);
    expect(keyForArmedPicker({ tag: "BUTTON", role: "combobox" }, "ArrowLeft")).toBe(false);
    expect(keyForArmedPicker({ tag: "BUTTON" }, "ArrowDown")).toBe(false);
    expect(keyForArmedPicker(null, "ArrowDown")).toBe(false);
  });
});
