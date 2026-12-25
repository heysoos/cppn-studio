// Focus that a click gives a button is dropped when the press ends. Left there, the next key would
// act on the button (Enter would click it again) and the browser would draw its focus ring, since a
// key was used. Tab still focuses and shows the ring. Text fields and selects keep focus, and so
// does anything inside [data-keeps-focus]. Sliders, ranges and radios keep it too, since their arrow
// keys step them (blurred, the arrows would nudge the selected layer instead), but marked
// [data-pointer-focus] until they lose it, which hides their ring (styles/app.css).
// A press on the canvas takes no focus itself, so a text field is left as it begins: its value is
// committed, and the keys (Space to pan, the tools) go to the canvas again.
import { describe, isTextEntry, keepsArrowKeys, type Focused } from "./keys";

type Read = (el: unknown) => (Focused & { keeps?: boolean; canvas?: boolean }) | null;

/** Whether focus given by a click stays: only where keys are meant to go next. */
export function keepsPointerFocus(el: Focused & { keeps?: boolean }): boolean {
  return !!el.keeps || keepsArrowKeys(el);
}

const quietDom = (el: unknown) => {
  const node = el as HTMLElement;
  node.setAttribute?.("data-pointer-focus", "");
  node.addEventListener?.("blur", () => node.removeAttribute("data-pointer-focus"), { once: true });
};

const readDom: Read = (el) => {
  const focused = describe(el as EventTarget);
  return focused && { ...focused, keeps: !!(el as HTMLElement).closest?.("[data-keeps-focus]"), canvas: !!(el as HTMLElement).closest?.(".canvas-view") };
};

type Blurrable = { blur(): void; contains?(other: unknown): boolean };

/** Listen on `win` (the window) for presses; returns the function that stops listening. */
export function dropPointerFocus(win: EventTarget, doc: { activeElement: unknown }, read: Read = readDom, quiet: (el: unknown) => void = quietDom): () => void {
  let pressed: unknown = null; // what the pointer went down on, while it is down
  let given: unknown = null; // what took focus during the press
  const onCanvas = (el: unknown) => !!el && !!read(el)?.canvas;
  const down = (e: Event) => {
    pressed = e.target;
    given = null;
    const el = doc.activeElement as Blurrable | null;
    const focused = el && read(el);
    if (focused && isTextEntry(focused) && !focused.canvas && onCanvas(e.target)) el.blur();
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
    if (!focused) return;
    if (!keepsPointerFocus(focused)) el.blur();
    else if (!isTextEntry(focused) && focused.tag !== "SELECT") quiet(el);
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
