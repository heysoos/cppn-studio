// Asking the engine for something it may fail to give this once (asked mid-undo, or while it was
// busy or starting): asked again after a while, a few times, so one failure is never the last word.
import { useEffect, useState } from "react";

/** How long to wait after each failure, in ms. Then it stops, until something changes. */
export const RETRIES = [500, 1000, 2000, 4000, 8000];

/** Calls `ask` after `wait` ms until it succeeds. Returns how to stop, after which nothing is told. */
export function keepAsking<T>(ask: () => Promise<T>, got: (answer: T) => void, failed: (error: unknown) => void, wait = 0): () => void {
  let live = true;
  let tries = 0;
  let timer: ReturnType<typeof setTimeout>;
  const go = () =>
    void ask().then(
      (answer) => live && got(answer),
      (error) => {
        if (!live) return;
        failed(error);
        if (live && tries < RETRIES.length) timer = setTimeout(go, RETRIES[tries++]);
      },
    );
  timer = setTimeout(go, wait);
  return () => {
    live = false;
    clearTimeout(timer);
  };
}

export type Picture = { url: string | null; failed: boolean };

/** A picture from the engine, as an address to draw at once. The last one stays while the next is on
 * its way, so dragging a slider never blanks it; `failed` while there is none to be had. */
export function usePicture(src: string | null): Picture {
  const [picture, setPicture] = useState<Picture>({ url: null, failed: false });
  useEffect(() => {
    if (!src) return setPicture({ url: null, failed: false });
    return keepAsking(
      async () => {
        const r = await fetch(src);
        if (!r.ok) throw new Error(`${r.status}`);
        return URL.createObjectURL(await r.blob());
      },
      (url) => setPicture({ url, failed: false }),
      () => setPicture({ url: null, failed: true }),
      150, // a drag asks once it pauses
    );
  }, [src]);
  const { url } = picture;
  useEffect(() => {
    if (url) return () => void setTimeout(() => URL.revokeObjectURL(url), 1000); // once what replaced it is drawn
  }, [url]);
  return picture;
}
