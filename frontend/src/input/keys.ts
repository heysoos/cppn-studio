// Which keys belong to the focused control rather than to the app's shortcuts.
export type Focused = { tag: string; type?: string; editable?: boolean; role?: string; inputMode?: string };

const NOT_TEXT = new Set(["range", "checkbox", "radio", "color", "button", "submit", "file"]);

/** Typing here should never trigger a shortcut. */
export function isTextEntry(el: Focused): boolean {
  if (el.editable) return true;
  if (el.tag === "TEXTAREA") return true;
  return el.tag === "INPUT" && !NOT_TEXT.has(el.type ?? "text");
}

/** A field for a number: Space is nothing to type there, so over the canvas it pans. */
export function noSpaces(el: Focused): boolean {
  return isTextEntry(el) && (el.inputMode === "decimal" || el.inputMode === "numeric");
}

/** Space held over the canvas: a drag pans, whatever the tool (set by components/CanvasView.tsx). */
export const space = { held: false };

/** Arrow keys step this control, so they must not also nudge the layer. */
export function keepsArrowKeys(el: Focused): boolean {
  return isTextEntry(el) || el.tag === "SELECT" || el.role === "slider" || (el.tag === "INPUT" && (el.type === "range" || el.type === "radio"));
}

export function describe(target: EventTarget | null): Focused | null {
  if (typeof HTMLElement === "undefined" || !(target instanceof HTMLElement)) return null;
  return { tag: target.tagName, type: target instanceof HTMLInputElement ? target.type : undefined, editable: target.isContentEditable, role: target.getAttribute("role") ?? undefined, inputMode: target.inputMode || undefined };
}

const CLOSERS = new Set(["Enter", "Escape"]); // the keys that close a window

/** Watches which closing keys are down. `mute()`, as a window closes, silences the ones that are:
 * a held key repeats, and must not go on into what was behind. Each is heard again once let go. */
export function heldKeys(win: EventTarget): { mute: () => void } {
  const down = new Set<string>();
  const muted = new Set<string>();
  win.addEventListener(
    "keydown",
    (e) => {
      const { key } = e as KeyboardEvent;
      if (muted.has(key)) {
        e.preventDefault();
        e.stopImmediatePropagation();
      } else if (CLOSERS.has(key)) down.add(key);
    },
    true,
  );
  win.addEventListener("keyup", (e) => [down, muted].forEach((s) => s.delete((e as KeyboardEvent).key)), true);
  win.addEventListener("blur", () => [down, muted].forEach((s) => s.clear())); // the key may be let go elsewhere
  return { mute: () => down.forEach((key) => muted.add(key)) };
}

// made as the page loads, so that it hears a key before anything else on the window does
const held = typeof window === "undefined" ? null : heldKeys(window);
/** To call as a window that Enter or Esc closes goes away. */
export const muteHeldKeys = (): void => held?.mute();
