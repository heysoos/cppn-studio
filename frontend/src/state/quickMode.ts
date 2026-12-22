// What turning Quick mask on and off does to the app's state (see quick.ts).
import { forMask, type Brush } from "./brush";
import type { Selection } from "./selection";
import type { AppState, Tool } from "./store";

export type QuickView = "overlay" | "mask";
export type Quick = {
  /** The selection it began with: Esc goes back to it. */
  before: Selection | null;
  /** The tool and the brush to give back. */
  tool: Tool;
  brush: Brush;
  view: QuickView;
};

const PAINTING: ReadonlySet<Tool> = new Set(["brush", "eraser", "fill"]);
/** The tools that work in Quick mask; any other ends it. */
const STAYS: ReadonlySet<Tool> = new Set([...PAINTING, "marquee", "hand"]);
export const staysQuick = (tool: Tool): boolean => STAYS.has(tool);

export function quickOn(state: AppState): Partial<AppState> {
  const quick: Quick = { before: state.selection, tool: state.tool, brush: state.brush, view: "overlay" };
  return { quick, tool: PAINTING.has(state.tool) ? state.tool : "brush", eyedropper: null, brush: { ...state.brush, ...forMask(state.brush), erase: false } };
}

export function quickOff(state: AppState): Partial<AppState> {
  return state.quick ? { quick: null, tool: state.quick.tool, brush: state.quick.brush } : {};
}
