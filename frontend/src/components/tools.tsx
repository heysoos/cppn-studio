// The tool bar's tools, top to bottom, with their keys (input/shortcuts.ts).
import { DEFAULT_COLOURS_KEY, SWAP_COLOURS_KEY } from "../state/brush";
import type { Tool } from "../state/store";
import { BrushIcon, BucketIcon, EraserIcon, EyedropperIcon, HandIcon, MarqueeIcon, MoveIcon, TypeIcon } from "./icons";

export const TOOLS: { tool: Tool; name: string; help: string; keys: string; icon: JSX.Element }[] = [
  { tool: "move", name: "Move", help: "Moves the selected layer; a click selects the layer under it.", keys: "`V` · `Shift`-click adds a layer · `Shift`-drag locks the direction · `Alt`-drag copies · `Ctrl+T` transforms", icon: <MoveIcon /> },
  { tool: "marquee", name: "Marquee", help: "Selects an area: tools then work only inside it.", keys: "`M` · `Shift` squares · `Alt` from the centre · `Ctrl+D` or `Esc` deselects", icon: <MarqueeIcon /> },
  { tool: "brush", name: "Brush", help: "Paints with the colour; on a mask, reveals or hides.", keys: `\`B\` · \`[\` \`]\` size · \`Shift+[\` \`Shift+]\` hardness · \`0\`–\`9\` opacity · ${SWAP_COLOURS_KEY} · ${DEFAULT_COLOURS_KEY}`, icon: <BrushIcon /> },
  { tool: "eraser", name: "Eraser", help: "Removes pixels; on a mask, hides.", keys: "`E`", icon: <EraserIcon /> },
  { tool: "fill", name: "Fill", help: "Fills with the colour, or lays a gradient.", keys: `\`Shift+G\` · Click fills · Drag lays a gradient · ${SWAP_COLOURS_KEY} · ${DEFAULT_COLOURS_KEY}`, icon: <BucketIcon /> },
  { tool: "eyedropper", name: "Eyedropper", help: "Takes a paint colour from the picture, as it shows.", keys: "`I` · Click or drag sets the foreground · `Alt` sets the background · `Esc` cancels a drag", icon: <EyedropperIcon /> },
  { tool: "text", name: "Type", help: "Adds text, or edits the text clicked.", keys: "`T` · Click for a line · Drag for a box · Click text to edit", icon: <TypeIcon /> },
  { tool: "hand", name: "Hand", help: "Moves the view.", keys: "`H` · Hold `Space` with any tool", icon: <HandIcon /> },
];
