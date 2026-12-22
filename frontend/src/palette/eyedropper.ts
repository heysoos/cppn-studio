// Picking a colour off the screen: the colour under the pointer, read from the canvas as it shows, or
// from the app's own pictures and plain backgrounds. Where nothing can be read truthfully (a gradient,
// a faded control, an icon) the answer is null: a colour is never guessed.
import { create } from "zustand";
import { rememberColours } from "../state/recent";
import { useApp, type Eyedropper } from "../state/store";
import type { RGB } from "./colour";
import { rgbToHex } from "./colour";

/** The canvas, for reading colours from. `begin` at the press: `live` follows the canvas as it
 * changes; otherwise it is read as it was at the press, so a colour that changes the picture does not
 * chase itself. `without`: a layer by itself as it reaches that effect. `read` takes window coordinates and gives null where the document is clear or ends. */
export type CanvasReader = { begin: (live: boolean, without?: Eyedropper["without"]) => void; read: (x: number, y: number) => string | null; end: () => void };

let canvas: CanvasReader | null = null;
/** The canvas registers itself here while it is on the page. */
export function setCanvasReader(reader: CanvasReader | null): void {
  canvas = reader;
}
export const canvasReader = (): CanvasReader | null => canvas;

/** What the chip beside the pointer shows while a colour is picked: `read` is false where there is
 * none to read, and `hex` is then the last one. */
export type Loupe = { x: number; y: number; hex: string | null; read: boolean };
export const useLoupe = create<{ loupe: Loupe | null }>()(() => ({ loupe: null }));
export const showLoupe = (loupe: Loupe | null): void => useLoupe.setState({ loupe });

/** The Eyedropper tool's pick: a paint colour, live; in the Recent row on release, back as it was on Esc. */
export function paintDropper(which: "colour" | "background"): Eyedropper {
  const before = useApp.getState().brush[which];
  const set = (hex: string) => useApp.getState().setBrush({ [which]: hex });
  return {
    pick: (hex, done) => {
      set(hex);
      if (done) rememberColours(hex);
    },
    cancel: () => set(before),
  };
}

export type RGBA = [number, number, number, number];

/** A computed CSS colour as 0-1 numbers; null for a notation not read here. */
export function parseCss(css: string): RGBA | null {
  if (css === "transparent") return [0, 0, 0, 0];
  const m = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:[\s,/]+([\d.]+)(%?))?\s*\)$/.exec(css);
  if (!m) return null;
  return [+m[1] / 255, +m[2] / 255, +m[3] / 255, m[4] === undefined ? 1 : +m[4] / (m[5] ? 100 : 1)];
}

/** What is seen through the surfaces under a point, topmost first; null unless they end opaque. A
 * surface that cannot be read (null) hides whatever is under it. */
export function seenThrough(surfaces: Iterable<RGBA | null>): string | null {
  const sum: RGB = [0, 0, 0];
  let left = 1; // the light still coming through
  for (const s of surfaces) {
    if (!s) return null;
    for (let i = 0; i < 3; i++) sum[i] += s[i] * s[3] * left;
    left *= 1 - s[3];
    if (left < 1 / 512) return rgbToHex(sum);
  }
  return null;
}

/** The colour of a pixel of the document (0-255, straight alpha): over its background if it has one,
 * else its own colour; null where it is clear. */
export function overBackground(rgba: ArrayLike<number>, background: RGB | null): string | null {
  const a = rgba[3] / 255;
  const own = [rgba[0] / 255, rgba[1] / 255, rgba[2] / 255] as RGB;
  if (background) return rgbToHex(own.map((c, i) => c * a + background[i] * (1 - a)) as RGB);
  return rgba[3] > 0 ? rgbToHex(own) : null;
}

type Size = { width: number; height: number };
/** Whether a pixel (device pixels from the top left) lies in a view, not outside its edges. */
export const withinView = ([x, y]: [number, number], view: Size & { dpr: number }): boolean => x >= 0 && y >= 0 && x < view.width * view.dpr && y < view.height * view.dpr;
/** The pixel of a picture shown in a box, for CSS object-fit; null beside the picture. */
export function pixelAt(box: Size, picture: Size, fit: string, x: number, y: number): [number, number] | null {
  if (!(box.width > 0 && box.height > 0 && picture.width > 0 && picture.height > 0)) return null;
  let [sx, sy] = [box.width / picture.width, box.height / picture.height];
  if (fit === "contain") sx = sy = Math.min(sx, sy);
  else if (fit === "cover") sx = sy = Math.max(sx, sy);
  else if (fit === "none") sx = sy = 1;
  else if (fit === "scale-down") sx = sy = Math.min(1, sx, sy);
  // centred, as object-position is by default
  const px = Math.floor((x - (box.width - picture.width * sx) / 2) / sx);
  const py = Math.floor((y - (box.height - picture.height * sy) / 2) / sy);
  return px >= 0 && py >= 0 && px < picture.width && py < picture.height ? [px, py] : null;
}

let one: CanvasRenderingContext2D | null = null;

/** The pixel of an image or a 2D canvas under a point; null when it cannot be read. */
function picturePixel(el: HTMLImageElement | HTMLCanvasElement, style: CSSStyleDeclaration, x: number, y: number): RGBA | null {
  if (style.objectPosition !== "50% 50%" || style.transform !== "none") return null;
  const image = el instanceof HTMLImageElement;
  if (image ? !el.complete : !el.getContext("2d")) return null; // still loading; or drawn by WebGL, whose pixels are gone once shown
  const r = el.getBoundingClientRect();
  const inset = (side: "Left" | "Top" | "Right" | "Bottom") => parseFloat(style[`border${side}Width`]) + parseFloat(style[`padding${side}`]);
  const box = { width: r.width - inset("Left") - inset("Right"), height: r.height - inset("Top") - inset("Bottom") };
  const picture = image ? { width: el.naturalWidth, height: el.naturalHeight } : { width: el.width, height: el.height };
  if (!picture.width || !picture.height) return null;
  const at = pixelAt(box, picture, style.objectFit, x - r.left - inset("Left"), y - r.top - inset("Top"));
  if (!at) return [0, 0, 0, 0];
  one ??= Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
  if (!one) return null;
  try {
    one.clearRect(0, 0, 1, 1);
    one.drawImage(el, at[0], at[1], 1, 1, 0, 0, 1, 1);
    const d = one.getImageData(0, 0, 1, 1).data;
    return [d[0] / 255, d[1] / 255, d[2] / 255, d[3] / 255];
  } catch {
    return null; // a picture from somewhere else
  }
}

/** Whether an element is drawn as its styles say, not faded, filtered or blended by itself or a parent. */
function plain(el: Element): boolean {
  for (let e: Element | null = el; e; e = e.parentElement) {
    const s = getComputedStyle(e);
    if (s.opacity !== "1" || s.filter !== "none" || s.mixBlendMode !== "normal") return false;
  }
  return true;
}

/** An element's own surfaces under a point, topmost first. */
function* surfacesOf(el: Element, x: number, y: number): Generator<RGBA | null> {
  if (el instanceof SVGElement && !(el instanceof SVGSVGElement)) return yield null; // a drawn shape: its line or its fill, not known which
  if (!plain(el)) return yield null;
  const style = getComputedStyle(el);
  if (el instanceof HTMLImageElement || el instanceof HTMLCanvasElement) yield picturePixel(el, style, x, y);
  if (style.backgroundImage !== "none") return yield null;
  yield parseCss(style.backgroundColor);
}

/** The colour seen at a point of the window, or null where none can be read. */
export function colourUnder(x: number, y: number): string | null {
  // a scrim only dims what is behind it: the colour is the undimmed one
  const stack = document.elementsFromPoint(x, y).filter((el) => !el.classList.contains("scrim"));
  if (stack[0]?.closest(".canvas-view")) return canvas?.read(x, y) ?? null;
  return seenThrough(
    (function* () {
      for (const el of stack) {
        if (el.closest(".canvas-view")) return yield null;
        yield* surfacesOf(el, x, y);
      }
    })(),
  );
}

type ScreenDropper = { open: (options?: { signal?: AbortSignal }) => Promise<{ sRGBHex: string }> };

/** The browser's own eyedropper, which picks anywhere on the screen, if it has one. */
export function screenDropper(): ScreenDropper | null {
  const Made = (globalThis as { EyeDropper?: new () => ScreenDropper }).EyeDropper;
  return Made ? new Made() : null;
}
