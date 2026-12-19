import { describe, expect, it } from "vitest";
import { toolCursor } from "./cursors";
import type { Tool } from "./state/store";

describe("the canvas cursor", () => {
  it("fill has its own bucket cursor, not the crosshair the marquee and brushes use", () => {
    expect(toolCursor("fill", false)).toBe("var(--cursor-fill)");
    expect(toolCursor("marquee", false)).toBe("crosshair");
    expect(toolCursor("brush", false)).toBe("crosshair");
  });

  it("the eyedropper wins", () => {
    expect(toolCursor("fill", true)).toBe("copy");
  });

  it("every tool that draws on the canvas picks its cursor distinctly from fill", () => {
    const tools: Tool[] = ["move", "rotate", "scale", "hand", "brush", "eraser", "marquee", "fill", "text"];
    const bucket = tools.filter((t) => toolCursor(t, false) === "var(--cursor-fill)");
    expect(bucket).toEqual(["fill"]);
  });
});
