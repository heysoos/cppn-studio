// The tool bar's tools, top to bottom, with their keys (input/shortcuts.ts).
import { DEFAULT_COLOURS_KEY } from "../state/brush";
import type { Tool } from "../state/store";
import { BrushIcon, BucketIcon, EraserIcon, HandIcon, MarqueeIcon, MoveIcon, TypeIcon } from "./icons";

export const TOOLS: { tool: Tool; title: string; icon: JSX.Element }[] = [
  { tool: "move", title: "Move (V) · click selects the layer under it · Shift adds · drag moves · Ctrl+T transforms", icon: <MoveIcon /> },
  { tool: "marquee", title: "Marquee (M) · Shift squares · Alt from the centre · Ctrl+D or Esc deselects", icon: <MarqueeIcon /> },
  { tool: "brush", title: `Brush (B) · [ ] size · Shift+[ ] hardness · 0-9 opacity · X: swap colours · ${DEFAULT_COLOURS_KEY}`, icon: <BrushIcon /> },
  { tool: "eraser", title: "Eraser (E) · removes pixels; on a mask, hides", icon: <EraserIcon /> },
  { tool: "fill", title: `Fill (G) · click fills · drag lays a gradient · X: swap colours · ${DEFAULT_COLOURS_KEY}`, icon: <BucketIcon /> },
  { tool: "text", title: "Type (T) · click for a line · drag for a box · click text to edit", icon: <TypeIcon /> },
  { tool: "hand", title: "Hand (H, or hold Space)", icon: <HandIcon /> },
];
