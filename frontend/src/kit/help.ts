// Help text lives on the element as data attributes. While the mouse is over an element inside a
// HoverScope (the side panel's settings), the help bar under the canvas shows it: one place to
// read, always the same place, a full line wide. Everywhere else (the Layers panel, the top bar,
// the tools, dialogs) it goes to the same bar, and a plain title is adopted as help: no tooltips.
import { create } from "zustand";
import { plainKeys } from "./keyText";

export const HELP_DEFAULT = "Point at anything to read what it does. Right-click resets a control.";

/** Attributes that give an element help text, under a name shown in bold. `keys` says how to use
 * it (drag, right-click…): the help bar shows it on a line of its own, so help never repeats it. */
export function helpAttrs(name: string | undefined, help: string | undefined, keys?: string): Record<string, string> {
  if (!help && !keys) return {};
  return { "data-help": help ?? "", ...(name && { "data-help-name": name }), ...(keys && { "data-help-keys": keys }) };
}

/** The keys line of a control that is dragged, from what it can do. */
export function dragKeys({ reset, lock, restarts }: { reset?: boolean; lock?: boolean; restarts?: boolean }): string {
  return ["Drag, `Shift` for fine", "Click the number to type", reset && "Right-click resets", lock && "`Alt`-click locks", restarts && "⟲ starts the network again"].filter(Boolean).join(" · ");
}

/** The keys line of a control that is clicked. */
export function clickKeys({ reset, restarts }: { reset?: boolean; restarts?: boolean }): string {
  return [reset && "Right-click resets", restarts && "⟲ starts the network again"].filter(Boolean).join(" · ");
}

export type Help = { name: string | null; text: string; keys: string | null } | null;

/** What the help bar shows: set by the HoverScope under the mouse, null when none is. */
export const useHelp = create<{ help: Help; show: (help: Help) => void }>((set) => ({
  help: null,
  show: (help) => set({ help }),
}));

type Pointed = { closest?: (selector: string) => Pointed | null; getAttribute?: (name: string) => string | null } | null;

/** The help of what is pointed at: the nearest element with help, its name and keys if it has them. */
export function pointedHelp(target: Pointed): Help {
  const element = target?.closest?.("[data-help]");
  const text = element?.getAttribute?.("data-help");
  if (!element || text == null) return null;
  return { name: element.getAttribute?.("data-help-name") ?? null, text, keys: element.getAttribute?.("data-help-keys") ?? null };
}

/** Help pointed at outside a HoverScope (the Layers panel, the top bar, the tools, dialogs): it goes
 * to the same help bar. Inside one, the scope has already shown it. */
export function showStrayHelp(target: Pointed): void {
  if (target?.closest?.(".hover-scope")) return;
  useHelp.getState().show(pointedHelp(target));
}

type Titled = { getAttribute(name: string): string | null; hasAttribute(name: string): boolean; setAttribute(name: string, value: string): void; removeAttribute(name: string): void } | null;

/** Turn a plain title into help, so the browser never shows its own tooltip: help already there
 * wins, and the title stays the control's accessible name. */
export function adoptTitle(element: Titled): void {
  const title = element?.getAttribute("title");
  if (!element || title == null) return;
  const adopted = element.hasAttribute("data-help-title"); // its help came from an earlier title
  if (adopted || !element.hasAttribute("aria-label")) element.setAttribute("aria-label", plainKeys(title));
  if (adopted || !element.hasAttribute("data-help")) {
    element.setAttribute("data-help", title);
    element.setAttribute("data-help-title", "");
  }
  element.removeAttribute("title");
}

/** All help, everywhere, shows in the help bar: titles are adopted as the mouse reaches them
 * (before any panel reads them), and help outside the panels is shown as well. */
export function installHelp(doc: Document): void {
  doc.addEventListener(
    "mouseover",
    (e) => {
      const target = e.target as Element | null;
      if (!target?.closest) return;
      for (let t = target.closest("[title]"); t; t = t.parentElement?.closest("[title]") ?? null) adoptTitle(t);
      showStrayHelp(target);
    },
    true,
  );
}
