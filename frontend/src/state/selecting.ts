// What waits for the selection. The engine works out a selection made of pixels (Ctrl-click on a layer's
// picture, a stroke in Quick mask), and its picture follows. Until both are here, whatever goes by the
// selection is held and then done in the order it came, so that none of it goes by the old one.
import { onCover } from "../render/covers";
import { selectionReady } from "./selection";
import { useApp, type AppState } from "./store";

let held: (() => void)[] = [];
let releasing = false; // one of those held is being done: what it asks for itself comes before the rest

export function selectionPending(state: AppState): boolean {
  return state.lastAck < state.selecting || (!!state.selection && !selectionReady(state.selection));
}

/** Whether something is held: what comes after it has to wait as well. */
export const holding = (): boolean => held.length > 0 && !releasing;

/** Runs `run` now, or once the selection is known. */
export function whenSelected(run: () => void): void {
  if (!holding() && !selectionPending(useApp.getState())) run();
  else if (releasing) held.unshift(run);
  else held.push(run);
}

function release(): void {
  if (releasing) return;
  releasing = true;
  try {
    while (held.length && !selectionPending(useApp.getState())) held.shift()!();
  } finally {
    releasing = false;
  }
}
useApp.subscribe(release);
onCover(release);

/** For tests. */
export function dropHeld(): void {
  held = [];
}
