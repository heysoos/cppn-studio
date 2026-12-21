import { describe, expect, it } from "vitest";
import { dropIndex, dropSide } from "./reorder";

// Indices count from the bottom of the stack (0), as the document stores them; the list shows the top first.
describe("dropping a layer row on another", () => {
  it("lands where the line is drawn: above the row from its upper half, below it from its lower half", () => {
    // stack [a0, b1, c2, d3]; drag a0 up onto d3
    expect(dropIndex(0, 3, "above")).toBe(3);
    expect(dropIndex(0, 3, "below")).toBe(2);
    // drag d3 down onto a0 (dragging down used to land below the row while the line showed above it)
    expect(dropIndex(3, 0, "above")).toBe(1);
    expect(dropIndex(3, 0, "below")).toBe(0);
    expect(dropIndex(3, 1, "above")).toBe(2);
  });

  it("does nothing when the layer would stay where it is", () => {
    expect(dropIndex(2, 2, "above")).toBeNull();
    expect(dropIndex(2, 1, "above")).toBeNull(); // just above the row below it: its own place
    expect(dropIndex(1, 2, "below")).toBeNull(); // just below the row above it
  });

  it("picks the side from the pointer's height in the row", () => {
    expect(dropSide(10, 0, 44)).toBe("above");
    expect(dropSide(30, 0, 44)).toBe("below");
  });
});
