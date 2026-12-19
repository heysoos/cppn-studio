// The All effects window's logic: which effects + Effect shows (the pins), searching the full list,
// moving through it by keyboard, and when Tab opens it. Pins are the user's, not the project's: they
// are kept in the app's local storage like the panel layout and the folds.
import { useSyncExternalStore } from "react";
import type { EffectSpec } from "../protocol";
import { isTextEntry, type Focused } from "../input/keys";

/** + Effect's tiles until the user pins others. Kinds this engine does not have are left out. */
export const DEFAULT_PINS = ["tone_curve", "hue_saturation", "invert", "blur", "sharpen", "threshold", "outline", "drop_shadow", "glow", "mirror"] as const;

// Named before the app became CPPN Studio; kept so saved choices carry over.
const KEY = "cppn-maker.effect-pins";

/** The kinds + Effect shows: the saved list (or the defaults when nothing is saved), those the catalogue has. */
export function pinnedKinds(saved: readonly string[] | null, catalogue: Record<string, EffectSpec>): Set<string> {
  return new Set((saved ?? DEFAULT_PINS).filter((kind) => kind in catalogue));
}

/** The saved list with `kind` pinned or unpinned. Defaults missing from this engine stay in it, for when they come. */
export function togglePin(saved: readonly string[] | null, kind: string): string[] {
  const pins = [...(saved ?? DEFAULT_PINS)];
  return pins.includes(kind) ? pins.filter((k) => k !== kind) : [...pins, kind];
}

type PinStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

/** The saved pins, in `storage`: null while the user keeps the defaults. */
export function pinStore(storage: PinStorage | null) {
  const read = (): string[] | null => {
    try {
      const raw = JSON.parse(storage?.getItem(KEY) ?? "null");
      return Array.isArray(raw) ? raw.filter((k): k is string => typeof k === "string") : null;
    } catch {
      return null;
    }
  };
  let pins = read();
  const listeners = new Set<() => void>();
  const save = (next: string[] | null) => {
    pins = next;
    try {
      if (next) storage?.setItem(KEY, JSON.stringify(next));
      else storage?.removeItem(KEY);
    } catch {
      /* private mode: pins last this run only */
    }
    listeners.forEach((fn) => fn());
  };
  return {
    get: () => pins,
    toggle: (kind: string) => save(togglePin(pins, kind)),
    reset: () => save(null),
    subscribe: (fn: () => void) => {
      listeners.add(fn);
      return () => void listeners.delete(fn);
    },
  };
}

export const pins = pinStore(typeof localStorage === "undefined" ? null : localStorage);

/** The pinned kinds, kept up to date. */
export function usePins(catalogue: Record<string, EffectSpec>): Set<string> {
  const saved = useSyncExternalStore(pins.subscribe, pins.get);
  return pinnedKinds(saved, catalogue);
}

const norm = (s: string) => s.trim().toLowerCase();

/** The effects that match what was typed (name, kind or help), by family in catalogue order; names first within a family. */
export function filterEffects(specs: readonly EffectSpec[], query: string): [string, EffectSpec[]][] {
  const q = norm(query);
  const named = (s: EffectSpec) => !q || s.label.toLowerCase().includes(q) || s.kind.replace(/_/g, " ").includes(q);
  const groups = new Map<string, EffectSpec[]>();
  for (const s of specs) if (named(s) || s.help.toLowerCase().includes(q)) groups.set(s.group, [...(groups.get(s.group) ?? []), s]);
  return [...groups].map(([g, list]) => [g, [...list.filter(named), ...list.filter((s) => !named(s))]]);
}

/** Where the typed words sit in a name: [start, end), or null. */
export function hitRange(label: string, query: string): [number, number] | null {
  const q = norm(query);
  const at = q ? label.toLowerCase().indexOf(q) : -1;
  return at < 0 ? null : [at, at + q.length];
}

/** The row after (+1) or before (-1) `cur` in reading order; the first when `cur` is not listed. */
export function moveCurrent(order: readonly string[], cur: string | null, step: 1 | -1): string | null {
  if (!order.length) return null;
  const at = cur === null ? -1 : order.indexOf(cur);
  if (at < 0) return order[0];
  return order[Math.max(0, Math.min(order.length - 1, at + step))];
}

/** The row level with `cur` in the next column right (+1) or left (-1); `cur` at the edge. */
export function sideways(rects: Record<string, { x: number; y: number }>, cur: string, dir: 1 | -1): string {
  const here = rects[cur];
  if (!here) return cur;
  const xs = [...new Set(Object.values(rects).map((r) => r.x))].sort((a, b) => a - b);
  const col = xs[xs.indexOf(here.x) + dir];
  if (col === undefined) return cur;
  let best = cur;
  let gap = Infinity;
  for (const [kind, r] of Object.entries(rects)) {
    if (r.x !== col) continue;
    const d = Math.abs(r.y - here.y);
    if (d < gap) [best, gap] = [kind, d];
  }
  return best;
}

type KeyLike = { key: string; shiftKey: boolean; ctrlKey: boolean; altKey: boolean; metaKey: boolean };
export type TabContext = {
  /** The focused element. */
  focused: Focused | null;
  /** Whether focus is inside a dialog. */
  inDialog: boolean;
  /** Whether a dialog (or this window) is already open. */
  dialogOpen: boolean;
  /** Whether the Effects tab is showing, or the mouse is over the canvas. */
  over: boolean;
};

/** Whether this key press opens All effects: a plain Tab while the Effects tab shows or over the canvas, unless typing or in a dialog. */
export function opensAllEffects(e: KeyLike, where: TabContext): boolean {
  if (e.key !== "Tab" || e.shiftKey || e.ctrlKey || e.altKey || e.metaKey) return false;
  if (where.dialogOpen || where.inDialog || !where.over) return false;
  return !(where.focused && isTextEntry(where.focused));
}

/** Where the window adds an effect, or that it needs a layer. */
export function whereLabel(layer: { effects: readonly unknown[] } | null): string {
  if (!layer) return "Select a layer to add";
  return layer.effects.length ? `Adds after step ${layer.effects.length}` : "Adds as step 1";
}
