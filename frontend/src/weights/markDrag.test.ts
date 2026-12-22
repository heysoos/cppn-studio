import { expect, it } from "vitest";
import { markDragKey } from "./markDrag";

const key = (k: string, mod = false, shiftKey = false) => ({ key: k, ctrlKey: mod, metaKey: false, shiftKey });

it("Esc cancels a mark's drag, and so does undo once it has moved", () => {
  expect(markDragKey(key("Escape"), false)).toBe("cancel");
  expect(markDragKey(key("z", true), true)).toBe("cancel");
  expect(markDragKey(key("z", true), false)).toBe("end"); // nothing dragged yet: the undo itself, and no drag left over
});
it("other keys wait for the drag to end", () => {
  expect(markDragKey(key("Z", true, true), true)).toBe("stop");
  expect(markDragKey(key("b"), true)).toBe("stop");
  expect(markDragKey(key("Control"), true)).toBe("pass");
});
