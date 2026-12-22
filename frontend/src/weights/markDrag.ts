// Keys pressed while a histogram's mark is held, as the Move tool's drags have them (CanvasView
// onDragKey): Esc, or undo once it has moved, cancels the drag; any other key waits for its end.
type Key = Pick<KeyboardEvent, "key" | "ctrlKey" | "metaKey" | "shiftKey">;

/** cancel: the key ends the drag and does nothing else; end: it ends the drag, then does its own work. */
export function markDragKey(e: Key, moved: boolean): "cancel" | "end" | "pass" | "stop" {
  if (["Control", "Meta", "Shift", "Alt", "CapsLock"].includes(e.key)) return "pass";
  const undo = (e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z";
  if (e.key === "Escape" || (undo && moved)) return "cancel";
  return undo ? "end" : "stop";
}
