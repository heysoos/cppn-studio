// What waits for the selection. The engine works out a selection made of pixels (Ctrl-click on a layer's
// picture, a stroke in Quick mask) and the one an undo goes back to, and its picture follows. Until they
// are here, whatever goes by the selection is held. So is all that is done after an undo that may bring or take layers. While something is held all that the user does after
// it is held too (input/gate.ts) and then done in order, each on what the one before it left.
import { onCover } from "../render/covers";
import { selectionReady } from "./selection";
import { layersComing, selectionComing, useApp, type AppState } from "./store";

/** `event`: an input event to be given to the page again. `ends`: it lets something go (a button, a key), so it is never dropped. */
type Held = { run: () => void; event?: boolean; ends?: boolean };
let held: Held[] = [];
let releasing = false; // one of those held is being done: what it asks for itself comes before the rest
let resting = false; // between two events, for the page to show what the first one changed

export function selectionPending(state: AppState): boolean {
  return selectionComing(state) || (!!state.selection && !selectionReady(state.selection));
}

const pending = (state: AppState): boolean => selectionPending(state) || layersComing(state);

/** Whether something is held: what comes after it has to wait as well. */
export const holding = (): boolean => held.length > 0 && !releasing;

/** Runs `run` now, or once the selection is known. */
export function whenSelected(run: () => void, how: Omit<Held, "run"> = {}): void {
  if (!holding() && !pending(useApp.getState())) run();
  else if (releasing) held.unshift({ run, ...how });
  else held.push({ run, ...how });
}

function release(): void {
  if (releasing || resting) return;
  while (held.length && !pending(useApp.getState())) {
    releasing = true;
    try {
      held.shift()!.run();
    } finally {
      releasing = false;
    }
    if (held[0]?.event) {
      resting = true;
      queueMicrotask(() => {
        resting = false;
        release();
      });
      return;
    }
  }
}

/** The connection went or came back. Edits made without one are lost, and so is what was held. */
function drop(): void {
  const ends = held.filter((h) => h.ends);
  held = [];
  for (const { run } of ends) run();
}

useApp.subscribe((state, previous) => {
  if (state.connected !== previous.connected) drop();
  release();
});
onCover(release);

// an edit that does not come from an event the gate holds (a slider, a list, an upload that has ended)
const { sendCmd } = useApp.getState();
useApp.setState({ sendCmd: (cmd, gesture) => (holding() ? whenSelected(() => sendCmd(cmd, gesture)) : sendCmd(cmd, gesture)) });

/** For tests. */
export function dropHeld(): void {
  held = [];
}
