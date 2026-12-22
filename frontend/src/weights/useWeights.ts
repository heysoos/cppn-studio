// A layer's weights from the engine (GET /api/layers/{id}/weights), fetched again when its picture
// changes, at most a few times a second.
import { useEffect, useRef, useState } from "react";
import { useApp } from "../state/store";
import { decode, type WeightsView } from "./view";

/** The last weights each layer had, so coming back to the Weights section or drawer shows them at once
 *  (then asks again) instead of an empty header and histogram until the engine answers. */
const lastViews = new Map<string, WeightsView>();
export const rememberWeights = (layerId: string, ref: boolean, view: WeightsView) => void lastViews.set(`${layerId}/${ref}`, view);

export function useWeights(layerId: string, paused = false, ref = false): WeightsView | null {
  const key = useApp((s) => s.renderKeys[layerId]);
  const [view, setView] = useState<WeightsView | null>(() => lastViews.get(`${layerId}/${ref}`) ?? null);
  const last = useRef(0);
  const shown = useRef(layerId);
  useEffect(() => {
    if (shown.current === layerId) return; // mounted with the remembered view
    shown.current = layerId;
    setView(lastViews.get(`${layerId}/${ref}`) ?? null);
  }, [layerId, ref]);
  useEffect(() => {
    if (paused) return;
    let live = true;
    const wait = Math.max(0, last.current + 400 - Date.now());
    const timer = window.setTimeout(async () => {
      last.current = Date.now();
      try {
        const response = await fetch(`/api/layers/${layerId}/weights${ref ? "?ref=1" : ""}`);
        if (live && response.ok) {
          const got = { ...decode(await response.json()), asked: key };
          rememberWeights(layerId, ref, got);
          setView(got);
        }
      } catch {
        // the status line says when the engine is unreachable
      }
    }, wait);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [layerId, key, paused, ref]);
  return view;
}

/** Every weight of the chain, biases left out, in one array. */
export function allWeights(view: WeightsView): Float32Array {
  const out = new Float32Array(view.layers.reduce((n, l) => n + l.w.length, 0));
  let at = 0;
  for (const l of view.layers) {
    out.set(l.w, at);
    at += l.w.length;
  }
  return out;
}
