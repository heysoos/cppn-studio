// Quick mask (Q): the selection as a mask to paint. Red is not selected; the brush, the eraser and fill
// add to it or take away. The strokes change the selection itself, each an undo step, so leaving the
// mode only puts the tool and the brush back.
import { onCover } from "../render/covers";
import { quickOff } from "./quickMode";
import { sameSelection, selectionReady, strongest } from "./selection";
import { useApp, type AppState } from "./store";

/** Whether a stroke takes away: Subtract, or the eraser. */
export const quickErases = (state: AppState): boolean => state.brush.erase || state.tool === "eraser";

/** Add or Subtract. The eraser only subtracts, so adding with it is done with the brush. */
export function setQuickErase(erase: boolean): void {
  const state = useApp.getState();
  if (!erase && state.tool === "eraser") state.setTool("brush");
  state.setBrush({ erase });
}

/** Leave: with the mask as the selection, or (`keep` false: Esc) with the selection there was before. */
export function leaveQuick(keep = true): void {
  const state = useApp.getState();
  if (!state.quick) return;
  const { before } = state.quick;
  useApp.setState(quickOff);
  // (a stroke still on its way is not in the selection here)
  if (!keep && (!sameSelection(state.selection, before) || state.lastAck < state.selecting)) state.setSelection(before, "Cancel quick mask");
}

export const WEAK = "No pixels are more than 50% selected, so the selection has no outline.";
let checking = false;

/** After leaving: a selection too weak for an outline says so, once its picture is here. */
function check(): void {
  const state = useApp.getState();
  if (!checking || state.lastAck < state.selecting) return;
  if (state.selection && !selectionReady(state.selection)) return;
  checking = false;
  if (state.selection && strongest(state.selection) < 0.5) state.notify(WEAK, "info");
}
onCover(check);

useApp.subscribe((state, previous) => {
  if (previous.quick && !state.quick) checking = true;
  else if (state.quick) checking = false;
  // picking another layer goes back to working on layers
  if (state.quick && previous.quick && state.selectedId !== previous.selectedId) return leaveQuick();
  check();
});
