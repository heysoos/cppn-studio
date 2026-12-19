// The mouse cursor over the canvas for each tool. Move, rotate, scale, hand and text are set by
// CSS (data-tool) or the text overlay; the tools that paint or select say so here.
import type { Tool } from "./state/store";

/** The cursor to put on the canvas, or "" to leave it to the stylesheet. */
export function toolCursor(tool: Tool, eyedropper: boolean): string {
  if (eyedropper) return "copy";
  if (tool === "fill") return "var(--cursor-fill)";
  if (tool === "brush" || tool === "eraser" || tool === "marquee") return "crosshair";
  return "";
}
