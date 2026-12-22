// The pictures that selections of pixels are made of, as the canvas draws with them: white, as opaque as
// each pixel is selected. The engine keeps them as assets (app/selecting.py); each is asked for once.

export type Cover = {
  /** The picture, then each time half as large: it is shown from the one nearest its size on screen. */
  levels: CanvasImageSource[];
  /** The first one's size in pixels. */
  width: number;
  height: number;
  /** The most that is selected anywhere, 0 to 1. */
  strongest: number;
};

const KEPT = 8; // the last pictures used: undo and redo then show at once
const covers = new Map<string, Cover | "asking" | "gone">(); // the last used is last
const listeners = new Set<() => void>();

/** Called when a picture asked for is there (or is found to be gone). */
export function onCover(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** Half the size, worked out off the page's thread. */
function halved(image: ImageBitmap): Promise<ImageBitmap> {
  return createImageBitmap(image, { resizeWidth: Math.max(1, Math.round(image.width / 2)), resizeHeight: Math.max(1, Math.round(image.height / 2)), resizeQuality: "medium" });
}

function put(asset: string, cover: Cover | "gone"): void {
  covers.delete(asset);
  covers.set(asset, cover);
  const old = [...covers].filter(([, c]) => c !== "asking");
  for (const [id, c] of old.slice(0, Math.max(0, old.length - KEPT))) {
    if (typeof c !== "string") c.levels.forEach((level) => (level as ImageBitmap).close?.());
    covers.delete(id);
  }
  listeners.forEach((fn) => fn());
}

async function load(asset: string): Promise<void> {
  try {
    const response = await fetch(`/api/assets/${asset}/cover`);
    if (!response.ok) return put(asset, "gone");
    const image = await createImageBitmap(await response.blob());
    const levels = [image];
    for (let last = image; Math.max(last.width, last.height) > 256; ) levels.push((last = await halved(last)));
    put(asset, { levels, width: image.width, height: image.height, strongest: Number(response.headers.get("X-Strongest") ?? 255) / 255 });
  } catch {
    covers.delete(asset); // the connection dropped: asked for again when it is next needed
  }
}

/** A picture, if it is here; if not it is asked for. */
export function coverOf(asset: string): Cover | null {
  const cover = covers.get(asset);
  if (cover === undefined) {
    covers.set(asset, "asking");
    void load(asset);
    return null;
  }
  if (typeof cover === "string") return null;
  covers.delete(asset); // the last used is dropped last
  covers.set(asset, cover);
  return cover;
}

/** Whether there is nothing to wait for before drawing with a picture. */
export const coverSettled = (asset: string): boolean => !!coverOf(asset) || covers.get(asset) === "gone";

let probe: CanvasRenderingContext2D | null = null;

/** How much is selected at a point of a picture, `u` and `v` 0 to 1 across and down it. */
export function coverAt(asset: string, u: number, v: number): number {
  const cover = coverOf(asset);
  if (!cover) return 0;
  if (!probe) {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [1, 1];
    probe = canvas.getContext("2d", { willReadFrequently: true })!;
  }
  const [x, y] = [Math.min(cover.width - 1, Math.floor(u * cover.width)), Math.min(cover.height - 1, Math.floor(v * cover.height))];
  probe.clearRect(0, 0, 1, 1);
  probe.drawImage(cover.levels[0], x, y, 1, 1, 0, 0, 1, 1);
  return probe.getImageData(0, 0, 1, 1).data[3] / 255;
}

/** For tests: a picture as if it had come. */
export function setCover(asset: string, cover: Cover | "gone"): void {
  put(asset, cover);
}
