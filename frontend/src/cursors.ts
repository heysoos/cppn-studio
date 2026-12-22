// The mouse cursor over the canvas for each tool. Hand and text are set by CSS (data-tool) or the
// text overlay; the Move tool and the tools that paint or select say so here.
import type { Tool } from "./state/store";

/** The Move tool's picture, as Photoshop's: an arrow with a four-way cross. Its button and its
 * cursor draw the same path (16 x 16). */
export const MOVE_SHAPE = "M2 1.5v8.6l2.1-2 1.4 3.1 1.2-.5-1.4-3h2.9ZM12 8.6v6.8M8.6 12h6.8M10.9 9.7l1.1-1.1 1.1 1.1M10.9 14.3l1.1 1.1 1.1-1.1M9.7 10.9 8.6 12l1.1 1.1M14.3 10.9l1.1 1.1-1.1 1.1";

/** A 24 px cursor of a 16 x 16 path, black outlined in white so it shows on any picture; `hot` is
 * the hotspot in the path's units. */
function outlined(d: string, hot: [number, number], fallback: string): string {
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 16 16'><g fill='none' stroke-linecap='round' stroke-linejoin='round'><path d='${d}' stroke='white' stroke-width='3'/><path d='${d}' stroke='black' stroke-width='1.1'/></g></svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${Math.round(hot[0] * 1.5)} ${Math.round(hot[1] * 1.5)}, ${fallback}`;
}

const MOVE_CURSOR = outlined(MOVE_SHAPE, [2, 1.5], "default");

/** With Alt held the Move tool drags a copy: two arrows, one behind the other, as Photoshop's. */
export const COPY_SHAPE = "M2 1.5v8.6l2.1-2 1.4 3.1 1.2-.5-1.4-3h2.9ZM7.5 5v8.6l2.1-2 1.4 3.1 1.2-.5-1.4-3h2.9Z";
const COPY_CURSOR = outlined(COPY_SHAPE, [2, 1.5], "copy");

/** The eyedropper, its tip at the bottom left. */
export const EYEDROPPER_SHAPE = "M10.5 2.5a1.8 1.8 0 0 1 2.6 2.6l-1.6 1.6.8.8-1.1 1.1-3.8-3.8 1.1-1.1.8.8zM8.3 5.9 3.6 10.6 3 13l2.4-.6 4.7-4.7";
export const EYEDROPPER_CURSOR = outlined(EYEDROPPER_SHAPE, [3, 13], "crosshair");

/** The cursor to put on the canvas, or "" to leave it to the stylesheet. `alt`: Alt is held. */
export function toolCursor(tool: Tool, eyedropper: boolean, alt = false): string {
  if (eyedropper || tool === "eyedropper") return EYEDROPPER_CURSOR;
  if (tool === "fill") return "var(--cursor-fill)";
  if (tool === "move") return alt ? COPY_CURSOR : MOVE_CURSOR;
  if (tool === "brush" || tool === "eraser" || tool === "marquee") return "crosshair";
  return "";
}
