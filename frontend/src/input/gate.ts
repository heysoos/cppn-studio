// While something waits for the selection (state/selecting.ts), the presses, clicks and keys that come
// after it wait behind it, whatever they are for, and are then given to the page again in the order they
// were made. So each finds the layer, the tool and the document as the ones before it left them.
import { holding, whenSelected } from "../state/selecting";
import { layersComing, useApp } from "../state/store";
import { describe, isTextEntry, type Focused } from "./keys";

const TYPES = ["pointerdown", "pointermove", "pointerup", "pointercancel", "click", "dblclick", "contextmenu", "keydown", "keyup"];
const PRESS_ENDS = new Set(["pointerup", "pointercancel"]);

/** What a held press was on: its drag goes there too, as nothing has captured the pointer yet. */
let pressed: EventTarget | null = null;
const again = new WeakSet<Event>(); // given to the page a second time

/** The browser's own work, which an event given a second time does not set off: typing, a list, a
 * slider, a key that presses the button in focus. (What such a control changes waits in sendCmd.) */
function browsers(event: Event, on: Focused | null): boolean {
  if (on && (isTextEntry(on) || on.tag === "SELECT" || (on.tag === "INPUT" && ["range", "color", "file"].includes(on.type ?? "")))) return true;
  if (!event.type.startsWith("key")) return false;
  const { key, ctrlKey, metaKey } = event as KeyboardEvent;
  if (key === "Tab" || /^F\d+$/.test(key)) return true;
  if ((ctrlKey || metaKey) && key.toLowerCase() === "v") return true; // its paste event follows, and waits by itself
  return (key === "Enter" || key === " ") && !!on && (["BUTTON", "A", "SUMMARY", "INPUT"].includes(on.tag) || on.role === "button");
}

/** Hold an input event until the selection is known. It goes no further now. */
export function holdEvent(event: Event): void {
  const { type } = event;
  const pointer = type.startsWith("pointer");
  if (type === "pointerdown") pressed = event.target;
  const target = (pointer && pressed) || event.target;
  if (PRESS_ENDS.has(type)) pressed = null;
  // AltGr is the one thing another event cannot read off this one
  if (!pointer && (event as KeyboardEvent).getModifierState?.("AltGraph")) Object.assign(event, { modifierAltGraph: true });
  const copy = new (event.constructor as new (type: string, like: object) => Event)(type, event);
  again.add(copy);
  event.stopImmediatePropagation();
  // (a pointer event's default is left: the focus, a drag of the row. So is Ctrl+C's and Ctrl+X's: the clipboard's own event)
  const { ctrlKey, metaKey, key } = event as KeyboardEvent;
  if (!pointer && !((ctrlKey || metaKey) && /^[cx]$/i.test(key ?? ""))) event.preventDefault();
  whenSelected(() => target?.dispatchEvent(copy), { event: true, ends: PRESS_ENDS.has(type) || type === "keyup" });
}

/** Whether an event begins something: a press, or a key that is no modifier and no undo or redo (those may follow each
 *  other at once). After an undo that may bring or take layers it waits to see them. */
function begins(event: Event): boolean {
  if (event.type === "pointerdown") return true;
  if (event.type !== "keydown") return false;
  const { key, ctrlKey, metaKey } = event as KeyboardEvent;
  return !["Control", "Shift", "Alt", "Meta", "AltGraph"].includes(key) && !((ctrlKey || metaKey) && /^[zy]$/i.test(key));
}

/** Listen on `win` before anything else does. */
export function gate(win: EventTarget): void {
  const onEvent = (event: Event) => {
    if (again.has(event)) return;
    if (!holding() && !(begins(event) && layersComing(useApp.getState()))) {
      if (event.type === "pointerdown" || PRESS_ENDS.has(event.type)) pressed = null;
      return;
    }
    if (event.type === "pointermove" && !(event as PointerEvent).buttons) return; // only looking
    if (!browsers(event, describe(event.target))) holdEvent(event);
  };
  for (const type of TYPES) win.addEventListener(type, onEvent, true);
}
