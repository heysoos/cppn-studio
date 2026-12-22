// The selections the page may still ask for though no step of the document has them: the one before
// Quick mask (Esc), the last one dropped (Reselect) and the one copied from (Paste). The engine is told
// of their pictures, which it would delete otherwise (app/selecting.py).
import { picturesOf } from "./selection";
import { useApp, type AppState } from "./store";

let told = "";

function tell(state: AppState): void {
  const kept = [state.quick?.before, state.lastSelection, state.copiedFrom];
  const pictures = [...new Set(kept.flatMap((selection) => (selection ? picturesOf(selection) : [])))].sort();
  if (pictures.join() === told) return;
  told = pictures.join();
  state.send({ type: "remember", pictures });
}

useApp.subscribe((state, previous) => {
  if (state.connected !== previous.connected) told = ""; // a new connection has been told nothing
  if (state.quick !== previous.quick || state.lastSelection !== previous.lastSelection || state.copiedFrom !== previous.copiedFrom || state.connected !== previous.connected) tell(state);
});
