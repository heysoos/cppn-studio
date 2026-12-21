// What a key does to text being typed: move the caret, extend the selection, delete, break the
// line, or end the edit. Characters themselves arrive as input, not here.
import { caret, caretPoint, collapsed, erase, lengthOf, lineEnd, lineStart, lineStep, ordered, replace, wordLeft, wordRight, type Selection } from "./editing";
import type { Layout } from "./layout";

export type KeyMods = { shift: boolean; mod: boolean };
export type KeyResult = { text: string; sel: Selection; goalX: number | null } | { end: "commit" | "undo" | "redo" } | null;

export function textKey(key: string, mods: KeyMods, text: string, sel: Selection, lay: Layout, goalX: number | null): KeyResult {
  const n = lengthOf(text);
  const { shift, mod } = mods;
  const to = (at: number, goal: number | null = null): KeyResult => ({ text, sel: shift ? { anchor: sel.anchor, focus: at } : caret(at), goalX: goal });
  const [a, b] = ordered(sel);
  switch (key) {
    case "ArrowLeft":
      if (!shift && !collapsed(sel)) return to(a);
      return to(mod ? wordLeft(text, sel.focus) : Math.max(0, sel.focus - 1));
    case "ArrowRight":
      if (!shift && !collapsed(sel)) return to(b);
      return to(mod ? wordRight(text, sel.focus) : Math.min(n, sel.focus + 1));
    case "ArrowUp":
    case "ArrowDown": {
      const x = goalX ?? caretPoint(lay, sel.focus).x;
      return to(lineStep(lay, sel.focus, key === "ArrowUp" ? -1 : 1, x), x);
    }
    case "Home":
      return to(mod ? 0 : lineStart(lay, sel.focus));
    case "End":
      return to(mod ? n : lineEnd(lay, sel.focus));
    case "Backspace":
    case "Delete": {
      const done = erase(text, sel, key === "Delete", mod);
      return { ...done, goalX: null };
    }
    case "Enter":
      if (mod) return { end: "commit" };
      return { ...replace(text, sel, "\n"), goalX: null };
    case "Escape":
      return { end: "commit" };
    case "Tab":
      return { text, sel, goalX }; // kept, so focus does not leave the text
  }
  if (mod && key.toLowerCase() === "a") return { text, sel: { anchor: 0, focus: n }, goalX: null };
  if (mod && key.toLowerCase() === "z") return { end: shift ? "redo" : "undo" };
  if (mod && key.toLowerCase() === "y") return { end: "redo" };
  return null;
}

/** True when a pointer event starts on the type overlay: the canvas's own move/pan drags stay out of it. */
export function typeOwns(target: unknown): boolean {
  const el = target as { closest?: (q: string) => unknown } | null;
  return !!el && typeof el.closest === "function" && !!el.closest(".text-overlay");
}

type Focused = { tag: string; role?: string } | null;

/** A key pressed while typing that belongs to the focused control instead: the up and down arrows
 * of an armed picker (the font button, a select such as the blend mode), which step it while it is
 * closed. Every other key still goes to the text. */
export function keyForArmedPicker(focused: Focused, key: string): boolean {
  if (!focused || (key !== "ArrowUp" && key !== "ArrowDown")) return false;
  return focused.tag === "SELECT" || focused.role === "combobox";
}
