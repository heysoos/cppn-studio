// The undo history as the History label, list and window show it. The engine keeps the steps; each
// state it sends says only what changed in them (HistoryPatch), and the pictures come on their own,
// while the History window is open.
import { create } from "zustand";
import type { HistoryPatch, Step } from "../protocol";

export type HistoryState = {
  /** Oldest first: where the history begins, then every step, the undone ones last. */
  steps: Step[];
  /** The id of the step the document is at. */
  at: number | null;
  /** Pictures of the document just after each step, as far as they are drawn; by step id. */
  pictures: Record<string, string>;
  /** The History window is open. */
  open: boolean;
};

export const useHistory = create<HistoryState>()(() => ({ steps: [], at: null, pictures: {}, open: false }));

/** The steps after a patch: the first `keep` from the step `first` on, then the new ones. */
export function patched(steps: Step[], patch: HistoryPatch): Step[] {
  const start = steps.findIndex((s) => s.id === patch.first);
  return [...(start < 0 ? [] : steps.slice(start, start + patch.keep)), ...patch.steps];
}

export function receiveHistory(patch: HistoryPatch): void {
  useHistory.setState((state) => {
    const steps = patched(state.steps, patch);
    const kept = Object.entries(state.pictures).filter(([id]) => steps.some((s) => String(s.id) === id));
    return { steps, at: patch.at, ...(kept.length < Object.keys(state.pictures).length ? { pictures: Object.fromEntries(kept) } : {}) };
  });
}

export function receivePictures(pictures: Record<string, string>): void {
  useHistory.setState((state) => ({ pictures: { ...state.pictures, ...pictures } }));
}

/** Where the document is in the steps; 0 before any are known. */
export const place = (steps: Step[], at: number | null): number => Math.max(0, steps.findIndex((s) => s.id === at));

/** A row of the short list: a step (the newest of its run), and how many steps it stands for. */
export type Run = { step: Step; index: number; count: number };

/** Newest first; the same edit to the same layer several times running is one row. The step the
 * document is at always begins a row, so that it can be marked, and so does the first undone one. */
export function runs(steps: Step[], cur: number): Run[] {
  const out: Run[] = [];
  for (let i = steps.length - 1; i >= 0; i--) {
    const step = steps[i];
    const last = out[out.length - 1];
    if (last && i > 0 && last.step.label === step.label && last.step.on === step.on && last.step.op === step.op && i !== cur && last.index > cur === i > cur) last.count += 1;
    else out.push({ step, index: i, count: 1 });
  }
  return out;
}

export const SHORT = 10;

/** The short list: ten rows around the one the document is at, up to three undone ones above it. */
export function shortList(steps: Step[], cur: number): Run[] {
  const all = runs(steps, cur);
  const from = Math.max(0, Math.min(all.findIndex((r) => r.index === cur) - 3, all.length - SHORT));
  return all.slice(from, from + SHORT);
}

/** The row that has a step, by itself or folded in it; -1 when none has. */
export function rowOf(rows: Run[], steps: Step[], id: number | null): number {
  const index = steps.findIndex((s) => s.id === id);
  return index < 0 ? -1 : rows.findIndex((r) => index <= r.index && index > r.index - r.count);
}

/** The step an arrow key goes to (`by`: 1 down, -1 up) from the one it is on, or from the current
 * one. `held`: a run is going on, and the undone steps are passed over. */
export function moveKey(rows: Run[], cur: number, key: number | null, by: 1 | -1, held: boolean): number | null {
  const open = rows.filter((r) => !held || r.index <= cur);
  const on = open.findIndex((r) => r.step.id === key);
  const from = on < 0 ? open.findIndex((r) => r.index === cur) : on;
  return open[Math.max(0, Math.min(open.length - 1, from + by))]?.step.id ?? null;
}

/** Where the window opens until it is moved: under the tool's bar, if the tool has one, and no
 * taller than the room there. */
export function openingPlace(bar: { bottom: number } | null, viewHeight: number): { top: number; height: number } {
  const top = bar ? Math.round(bar.bottom) + 6 : 48;
  return { top, height: Math.max(180, Math.min(440, viewHeight - top - 12)) };
}

export type StepKind = "brush" | "eraser" | "fill" | "marquee" | "mask" | "fx" | "net" | "train" | "text" | "open" | "merge" | "mergeVisible" | "stamp" | "layer";

const KINDS: Record<string, StepKind> = {
  paint: "brush",
  fill: "fill",
  clear: "eraser",
  set_selection: "marquee",
  select_pixels: "marquee",
  set_mask: "mask",
  set_mask_props: "mask",
  apply_mask: "mask",
  add_effect: "fx",
  set_effect: "fx",
  move_effect: "fx",
  remove_effect: "fx",
  apply_effects: "fx",
  set_net: "net",
  apply_preset: "net",
  reseed: "net",
  set_z: "net",
  set_weights: "net",
  scale_weights: "net",
  reset_weights: "net",
  train: "train",
  set_train: "train",
  set_rate: "train",
  reset_rates: "train",
  merge_layers: "merge",
  merge_visible: "mergeVisible",
  stamp_visible: "stamp",
  add_text: "text",
  set_text: "text",
  open: "open",
  new: "open",
};

/** Whether `count` undos or redos from the current step, or a jump to the step `to`, may pass one that
 * changes the selection, or (`regroups`) the layers. Which of them are done already is not known here: all within reach count. */
export function mayPass(what: "selects" | "regroups", { steps, at }: Pick<HistoryState, "steps" | "at">, count: number, to?: number): boolean {
  const cur = place(steps, at);
  const goal = to === undefined ? cur : place(steps, to);
  return steps.slice(Math.max(0, Math.min(cur, goal) - count + 1), Math.max(cur, goal) + count + 1).some((s) => s[what]);
}

/** Which icon a step gets, from the command it began with. */
export function kindOf(step: Step): StepKind {
  return step.label === "Erase" ? "eraser" : (KINDS[step.op] ?? "layer");
}

/** What the top bar calls the last step: "Open" alone for a project just opened, whose name is beside it. */
export const shortLabel = (step: Step): string => (step.op === "open" ? step.label.split(" ")[0] : step.label);

/** Whether going from one step to a later one passes a duplication, whose copies are then selected again. */
export function passesCopies(steps: Step[], from: number, to: number): boolean {
  return steps.slice(from + 1, to + 1).some((s) => /^Duplicate (layer|group)/.test(s.label));
}
