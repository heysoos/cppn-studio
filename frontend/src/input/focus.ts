// Focus that a click gives a button is dropped when the press ends. Left there, the next key would
// act on the button (Enter clicks it again: Enter after E went back to the brush button clicked
// before) and the browser would draw its focus ring, since a key was used. Tab still focuses and
// shows the ring. Text fields and selects keep focus, and so does anything inside
// [data-keeps-focus] (a control whose arrow keys step it after a click).
import { describe, isTextEntry, type Focused } from "./keys";

type Read = (el: unknown) => (Focused & { keeps?: boolean }) | null;

/** Whether focus given by a click stays: only where keys are meant to go next. */
export function keepsPointerFocus(el: Focused & { keeps?: boolean }): boolean {
  return !!el.keeps || isTextEntry(el) || el.tag === "SELECT";
}

const readDom: Read = (el) => {
  const focused = describe(el as EventTarget);
  return focused && { ...focused, keeps: !!(el as HTMLElement).closest?.("[data-keeps-focus]") };
};

type Blurrable = { blur(): void; contains?(other: unknown): boolean };

/** Listen on `win` (the window) for presses; returns the function that stops listening. */
export function dropPointerFocus(win: EventTarget, doc: { activeElement: unknown }, read: Read = readDom): () => void {
  let pressed: unknown = null; // what the pointer went down on, while it is down
  let given: unknown = null; // what took focus during the press
  const down = (e: Event) => {
    pressed = e.target;
    given = null;
  };
  const focusIn = (e: Event) => {
    if (pressed) given = e.target;
  };
  const up = () => {
    const el = doc.activeElement as Blurrable | null;
    // focus the press gave, or that the pressed control had already (Tab, then a click on it)
    const took = el && (el === given || (pressed && el.contains?.(pressed)));
    pressed = given = null;
    if (!el || !took) return;
    const focused = read(el);
    if (focused && !keepsPointerFocus(focused)) el.blur();
  };
  win.addEventListener("pointerdown", down, true);
  win.addEventListener("focusin", focusIn, true);
  win.addEventListener("pointerup", up);
  win.addEventListener("pointercancel", up);
  return () => {
    win.removeEventListener("pointerdown", down, true);
    win.removeEventListener("focusin", focusIn, true);
    win.removeEventListener("pointerup", up);
    win.removeEventListener("pointercancel", up);
  };
}
