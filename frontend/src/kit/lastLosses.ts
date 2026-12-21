import type { HistoryRow } from "../protocol";

type Losses = { total: number | null; objectives: Record<string, number> };

/** The total and each goal's loss to show: the live ones while training, else the last the loss
 * chart has (after opening, undo, redo or a pause), else the status's own. None with no history. */
export function shownLosses(status: { status: string; losses: Losses } | null, history: HistoryRow[]): { total: number | null | undefined; objectives: Record<string, number> } {
  if (status?.status === "running") return status.losses;
  const last = history[history.length - 1];
  if (last) return { total: last[1], objectives: last[2] };
  return status ? status.losses : { total: undefined, objectives: {} };
}
