// Ctrl-click on a layer's picture in the list, or its mask's: selects its pixels, and does nothing else
// a press there does (choosing the layer, clipping it, dragging it, editing its text).
import type { HTMLAttributes, MouseEvent } from "react";
import { selectPixels } from "../actions";

const held = (e: { ctrlKey: boolean; metaKey: boolean }): boolean => e.ctrlKey || e.metaKey;

export function pickPixels(id: string, on: "layer" | "mask"): HTMLAttributes<HTMLElement> & { "data-pixels": string } {
  const only = (then?: (e: MouseEvent) => void) => (e: MouseEvent) => {
    if (!held(e)) return;
    e.preventDefault();
    e.stopPropagation();
    then?.(e);
  };
  return {
    "data-pixels": on,
    // (not prevented: the press would then not become a click)
    onPointerDownCapture: (e) => {
      if (held(e) && e.button === 0) e.stopPropagation();
    },
    onClickCapture: only((e) => selectPixels(id, on, e)),
    onDoubleClickCapture: only(),
  };
}

/** Marks the list while Ctrl is held, which outlines the picture pointed at. For a `ref`. */
export function ctrlOver(list: HTMLElement | null): void {
  stop?.();
  stop = null;
  if (!list) return;
  const note = (e: KeyboardEvent | PointerEvent) => list.toggleAttribute("data-ctrl", held(e));
  const off = () => list.removeAttribute("data-ctrl");
  window.addEventListener("keydown", note);
  window.addEventListener("keyup", note);
  window.addEventListener("blur", off);
  list.addEventListener("pointerover", note); // pressed while another window had the keys
  stop = () => {
    window.removeEventListener("keydown", note);
    window.removeEventListener("keyup", note);
    window.removeEventListener("blur", off);
    list.removeEventListener("pointerover", note);
  };
}
let stop: (() => void) | null = null;
