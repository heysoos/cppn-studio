import { afterTransform } from "../actions";
import { noteRedo, useApp } from "../state/store";
import { commitText } from "../text/session";
import { passesCopies, place, useHistory } from "./steps";

/** Go to a step picked in the history: the engine undoes or redoes until it is there. The step is
 * named, not counted to, so edits still on their way to the engine cannot make it land on another.
 * An open text edit ends first, and an open free transform is asked about, as for any other tool. */
export function goToStep(id: number): void {
  if (id === useHistory.getState().at) return;
  afterTransform(() => {
    commitText();
    const { steps, at } = useHistory.getState();
    const from = place(steps, at);
    const to = steps.findIndex((s) => s.id === id);
    if (to > from) noteRedo(passesCopies(steps, from, to) ? id : null);
    useApp.getState().send({ type: "jump", step: id });
  });
}
