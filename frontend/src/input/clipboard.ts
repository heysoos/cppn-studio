// The system clipboard. What CPPN Studio copies stays in the engine (layers with their weights, or
// pixels and where they were); copying also marks the system clipboard as ours, so a later Ctrl+V
// can tell our copy from an image copied in another app since, which is pasted as an image layer.
import { pasteImages, pasteLayers, useUi } from "../actions";
import { useApp } from "../state/store";
import { describe, isTextEntry } from "./keys";

export const MARK = "application/x-cppn-studio";
const PASTE_WAIT_MS = 150; // how long Ctrl+V waits for the browser's paste event before pasting ours

let pending: ReturnType<typeof setTimeout> | null = null;

function ignored(event: Event): boolean {
  const focused = describe(event.target);
  return (!!focused && isTextEntry(focused)) || !!useUi.getState().dialog || !useApp.getState().doc;
}

/** Ctrl+V: the paste event that follows says what to paste; without one, our own copy. */
export function pasteSoon(): void {
  if (pending) clearTimeout(pending);
  pending = setTimeout(() => {
    pending = null;
    pasteLayers();
  }, PASTE_WAIT_MS);
}

/** What a paste brings: our own copy, or images from another app. */
export function pasteSource(types: readonly string[], files: readonly File[]): "ours" | "images" {
  if (types.includes(MARK)) return "ours";
  return files.some((file) => file.type.startsWith("image/")) ? "images" : "ours";
}

/** copy and cut: the engine holds what was copied (Ctrl+C or Ctrl+X did that); the system clipboard
 * is marked as ours, which also forgets what another app put there. */
export function onCopy(event: ClipboardEvent): void {
  if (ignored(event) || !event.clipboardData) return;
  event.clipboardData.setData(MARK, "1");
  event.preventDefault();
}

export function onPaste(event: ClipboardEvent): void {
  if (ignored(event)) return;
  if (pending) clearTimeout(pending);
  pending = null;
  event.preventDefault();
  const data = event.clipboardData;
  const files = data ? Array.from(data.files) : [];
  if (pasteSource(data ? Array.from(data.types) : [], files) === "images") void pasteImages(files.filter((file) => file.type.startsWith("image/")));
  else pasteLayers();
}
