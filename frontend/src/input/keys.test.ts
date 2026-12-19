import { describe, expect, it } from "vitest";
import { isTextEntry, keepsArrowKeys } from "../input/keys";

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
