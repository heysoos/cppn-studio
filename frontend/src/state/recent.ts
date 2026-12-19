// Recently used paint colours (brush, fill, gradient): newest first, each once, the last few,
// kept between runs in localStorage like the other UI preferences.
import { useSyncExternalStore } from "react";

export const MAX_RECENT = 20;
const KEY = "cppn:recent-colours";
const HEX = /^#[0-9a-f]{6}$/i;

/** `colour` at the front of `list`, once, with no more than MAX_RECENT kept. */
export function remember(list: string[], colour: string): string[] {
  const c = colour.toLowerCase();
  return [c, ...list.filter((x) => x.toLowerCase() !== c)].slice(0, MAX_RECENT);
}

export const forget = (list: string[], colour: string): string[] => list.filter((x) => x.toLowerCase() !== colour.toLowerCase());

/** The saved list, or an empty one when it is missing or unreadable. */
export function parseRecent(raw: string | null): string[] {
  try {
    const v = JSON.parse(raw ?? "[]");
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && HEX.test(x)).map((x) => x.toLowerCase()).slice(0, MAX_RECENT) : [];
  } catch {
    return [];
  }
}

let recent: string[] = typeof localStorage === "undefined" ? [] : parseRecent(localStorage.getItem(KEY));
const listeners = new Set<() => void>();

function set(next: string[]): void {
  recent = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(recent));
  } catch {
    /* private mode: the list lasts this run only */
  }
  listeners.forEach((fn) => fn());
}

/** A colour was painted with: a stroke, a fill, a gradient's two ends. */
export const rememberColours = (...colours: string[]): void => set(colours.reduceRight((list, c) => remember(list, c), recent));
export const dropColour = (colour: string): void => set(forget(recent, colour));

export function useRecentColours(): string[] {
  return useSyncExternalStore(
    (fn) => (listeners.add(fn), () => listeners.delete(fn)),
    () => recent,
    () => recent,
  );
}
