// The fonts installed on this computer, as the engine found them (/api/fonts): grouped into families,
// searched, remembered when used, and loaded into the page with FontFace from the same files the
// engine draws with.

import { useSyncExternalStore } from "react";
import type { Metrics } from "./layout";

export type FaceInfo = { id: string; family: string; style: string; weight: number; italic: boolean };
export type Family = { name: string; faces: FaceInfo[] };

/** As the engine's text/fonts.py: what draws a layer whose font is not installed. */
export const FALLBACK_FAMILIES = ["Arial", "Segoe UI", "Helvetica", "DejaVu Sans", "Liberation Sans", "Noto Sans"];
const RECENT_KEY = "cppn.recentFonts";
const MOST_RECENT = 6;

export function familiesOf(list: FaceInfo[]): Family[] {
  const out: Family[] = [];
  const byName = new Map<string, Family>();
  for (const face of list) {
    let fam = byName.get(face.family.toLowerCase());
    if (!fam) {
      fam = { name: face.family, faces: [] };
      byName.set(face.family.toLowerCase(), fam);
      out.push(fam);
    }
    fam.faces.push(face);
  }
  return out;
}

/** Families whose name has `query`: those that start with it first, then those with a word that does. */
export function searchFamilies(fams: Family[], query: string): Family[] {
  const q = query.trim().toLowerCase();
  if (!q) return fams;
  const rank = (name: string) => {
    const n = name.toLowerCase();
    if (n.startsWith(q)) return 0;
    if (n.split(/[\s-]+/).some((w) => w.startsWith(q))) return 1;
    return n.includes(q) ? 2 : -1;
  };
  return fams
    .map((f) => [f, rank(f.name)] as const)
    .filter(([, r]) => r >= 0)
    .sort((a, b) => a[1] - b[1])
    .map(([f]) => f);
}

export function pushRecent(recent: string[], family: string): string[] {
  return [family, ...recent.filter((f) => f.toLowerCase() !== family.toLowerCase())].slice(0, MOST_RECENT);
}

/** The family's plain face: upright, nearest to regular weight. */
export function regularFace(faces: FaceInfo[]): FaceInfo {
  const score = (f: FaceInfo) => [f.italic ? 1 : 0, Math.abs(f.weight - 400), f.style.toLowerCase() === "regular" ? 0 : 1];
  return [...faces].sort((a, b) => {
    const [x, y] = [score(a), score(b)];
    return x[0] - y[0] || x[1] - y[1] || x[2] - y[2];
  })[0];
}

/** The face that draws `family` `style`, and whether it is that face: the engine's rules. */
export function resolveFace(list: FaceInfo[], family: string, style: string): { face: FaceInfo | null; exact: boolean } {
  const fam = list.filter((f) => f.family.toLowerCase() === family.toLowerCase());
  const exact = fam.find((f) => f.style.toLowerCase() === style.toLowerCase());
  if (exact) return { face: exact, exact: true };
  if (fam.length) return { face: regularFace(fam), exact: false };
  for (const name of FALLBACK_FAMILIES) {
    const f = list.filter((x) => x.family.toLowerCase() === name.toLowerCase());
    if (f.length) return { face: regularFace(f), exact: false };
  }
  return { face: list[0] ?? null, exact: false };
}

/** The style to keep when moving to another family: the same name, else the same weight and slant. */
export function closestStyle(faces: FaceInfo[], from: FaceInfo | null): FaceInfo {
  if (!from) return regularFace(faces);
  const same = faces.find((f) => f.style.toLowerCase() === from.style.toLowerCase());
  if (same) return same;
  return [...faces].sort((a, b) => Number(a.italic !== from.italic) - Number(b.italic !== from.italic) || Math.abs(a.weight - from.weight) - Math.abs(b.weight - from.weight))[0];
}

// ------------------------------------------------------------------ loading

export const cssFamily = (id: string) => `cppnf-${id}`;

type FontState = { list: FaceInfo[] | null; families: Family[]; loaded: Set<string>; recent: string[] };
let state: FontState = { list: null, families: [], loaded: new Set(), recent: readRecent() };
const listeners = new Set<() => void>();
const set = (next: Partial<FontState>) => {
  state = { ...state, ...next };
  listeners.forEach((l) => l());
};
const subscribe = (l: () => void) => {
  listeners.add(l);
  return () => listeners.delete(l);
};

function readRecent(): string[] {
  try {
    const raw = JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]");
    return Array.isArray(raw) ? raw.filter((x) => typeof x === "string") : [];
  } catch {
    return [];
  }
}

export function useFonts(): FontState {
  return useSyncExternalStore(subscribe, () => state);
}

export function fontState(): FontState {
  return state;
}

let listing: Promise<FaceInfo[]> | null = null;
export function loadFontList(): Promise<FaceInfo[]> {
  if (!listing) {
    listing = fetch("/api/fonts")
      .then((r) => (r.ok ? r.json() : []))
      .then((list: FaceInfo[]) => {
        set({ list, families: familiesOf(list) });
        return list;
      })
      .catch(() => {
        listing = null;
        return [];
      });
  }
  return listing;
}

export function rememberFont(family: string): void {
  const recent = pushRecent(state.recent, family);
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(recent));
  } catch {
    /* private mode: kept for this session only */
  }
  set({ recent });
}

const faces = new Map<string, Promise<void>>();
/** Load a face into the page; resolves when canvases can draw with it. */
const failed = new Set<string>();
/** The page could not load this face or its measurements (the browser refused the file); the
 * engine can still draw it. Not asked for again. */
export const faceFailed = (id: string) => failed.has(id);

export function loadFace(id: string): Promise<void> {
  if (failed.has(id)) return Promise.resolve();
  let p = faces.get(id);
  if (!p) {
    const face = new FontFace(cssFamily(id), `url(/api/fonts/${id}/file)`);
    p = face
      .load()
      .then((f) => {
        document.fonts.add(f);
        set({ loaded: new Set([...state.loaded, id]) });
      })
      .catch(() => {
        faces.delete(id);
        failed.add(id);
      });
    faces.set(id, p);
  }
  return p;
}

const metrics = new Map<string, Metrics>();
const metricsLoading = new Map<string, Promise<Metrics | null>>();
export function metricsOf(id: string): Metrics | null {
  return metrics.get(id) ?? null;
}

export function loadMetrics(id: string): Promise<Metrics | null> {
  const have = metrics.get(id);
  if (have) return Promise.resolve(have);
  let p = metricsLoading.get(id);
  if (!p) {
    p = fetch(`/api/fonts/${id}/metrics`)
      .then((r) => (r.ok ? r.json() : null))
      .then((m: Metrics | null) => {
        metricsLoading.delete(id);
        if (m) {
          metrics.set(id, m);
          set({ loaded: new Set(state.loaded) }); // let views that wait for metrics draw
        } else failed.add(id);
        return m;
      })
      .catch(() => {
        metricsLoading.delete(id);
        failed.add(id);
        return null;
      });
    metricsLoading.set(id, p);
  }
  return p;
}

/** Everything a text layer needs to be drawn in the page: its face's metrics and the face itself. */
export async function readyFace(id: string): Promise<Metrics | null> {
  if (failed.has(id)) return null;
  const [m] = await Promise.all([loadMetrics(id), loadFace(id)]);
  return m;
}
