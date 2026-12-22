import { afterTransform } from "../actions";
import { noteRedo, useApp } from "../state/store";
import { commitText } from "../text/session";
import { passesCopies, place, useHistory } from "./steps";

/** Whether a run is going on. Leaving it for an undone step would delete that step. */
export const running = (state: { training: { status: string } | null }): boolean => state.training?.status === "running";

/** The step last asked for, until the engine says it is there. */
let asked: number | null = null;
useHistory.subscribe((s) => {
  if (s.at === asked || !s.steps.some((step) => step.id === asked)) asked = null;
});

/** Go to a step picked in the history: the engine undoes or redoes until it is there. The step is
 * named, not counted to, so edits still on their way to the engine cannot make it land on another.
 * An open text edit ends first, and an open free transform is asked about, as for any other tool.
 * The step marked current is asked for too: that mark is behind while a jump or an edit is on its way. */
export function goToStep(id: number): void {
  const app = useApp.getState();
  const { steps, at } = useHistory.getState();
  if (running(app) && steps.findIndex((s) => s.id === id) > place(steps, at)) return;
  if (id === at && app.transforming && asked === null && app.lastAck >= app.lastSeq) return; // it is there: nothing to ask about
  afterTransform(() => {
    commitText();
    const { steps, at } = useHistory.getState();
    const from = place(steps, asked ?? at);
    const to = steps.findIndex((s) => s.id === id);
    if (to > from) noteRedo(passesCopies(steps, from, to) ? id : null);
    asked = id === at ? null : id;
    useApp.getState().goStep({ type: "jump", step: id });
  });
}
