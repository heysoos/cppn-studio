import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { MoveIcon } from "./components/icons";
import { COPY_SHAPE, EYEDROPPER_CURSOR, MOVE_SHAPE, toolCursor } from "./cursors";
import type { Tool } from "./state/store";

describe("the canvas cursor", () => {
  it("fill has its own bucket cursor, not the crosshair the marquee and brushes use", () => {
    expect(toolCursor("fill", false)).toBe("var(--cursor-fill)");
    expect(toolCursor("marquee", false)).toBe("crosshair");
    expect(toolCursor("brush", false)).toBe("crosshair");
  });

  it("the eyedropper wins", () => {
    expect(toolCursor("fill", true)).toBe(EYEDROPPER_CURSOR);
  });

  it("every tool that draws on the canvas picks its cursor distinctly from fill", () => {
    const tools: Tool[] = ["move", "hand", "brush", "eraser", "marquee", "fill", "text"];
    const bucket = tools.filter((t) => toolCursor(t, false) === "var(--cursor-fill)");
    expect(bucket).toEqual(["fill"]);
  });
});

describe("the Move tool", () => {
  it("is Photoshop's: an arrow with a four-way cross, the same picture on its button and as its cursor", () => {
    expect(renderToStaticMarkup(<MoveIcon />)).toContain(MOVE_SHAPE);
    const cursor = toolCursor("move", false);
    expect(cursor).toContain(encodeURIComponent(MOVE_SHAPE));
    expect(cursor).toMatch(/\) \d+ \d+, default$/); // hotspot at the arrow's tip; a plain arrow where SVG cursors fail
  });

  it("shows two arrows while Alt would drag a copy; no other tool does", () => {
    expect(toolCursor("move", false, true)).toContain(encodeURIComponent(COPY_SHAPE));
    expect(toolCursor("marquee", false, true)).toBe("crosshair");
    expect(toolCursor("move", true, true)).toBe(EYEDROPPER_CURSOR); // the eyedropper still wins
  });
});
