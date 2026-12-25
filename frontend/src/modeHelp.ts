// What the help bar says while layers or the canvas are being transformed and nothing is pointed at:
// how to drag, and the keys that change it.
import { boxOpen, useCanvasBox } from "./canvasBox/state";
import type { Help } from "./kit/help";

const CANVAS_KEYS = "`Shift` keeps proportions · `Alt` from the centre · `Ctrl` snaps · `Shift+G` grid · `Enter` applies · `Esc` cancels";
const LAYER_KEYS = "`Shift` keeps proportions, locks the direction, turns by 15° · `Alt` from the centre · `Enter` applies · `Esc` cancels";

const CANVAS: Help = { name: "Transform canvas", text: "Drag a side or corner to crop or let in more, the inside to slide over the art.", keys: CANVAS_KEYS };
const LAYER: Help = { name: "Transform", text: "Drag a handle to stretch, the inside to move, outside the box to turn.", keys: LAYER_KEYS };

export function modeHelp(transforming: boolean, box: ReturnType<typeof useCanvasBox.getState>): Help {
  return boxOpen(box) ? CANVAS : transforming ? LAYER : null;
}
