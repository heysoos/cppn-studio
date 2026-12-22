import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";

/** How much of a moved window stays on screen: its title bar's height, and a strip at each side. */
const KEEP_Y = 40;
const KEEP_X = 80;

type Box = { left: number; top: number; width: number };
type View = { width: number; height: number };

/** An offset from where the window opens, held so its title bar can't leave the screen. */
export function clampOffset(x: number, y: number, base: Box, view: View) {
  const left = Math.min(Math.max(base.left + x, KEEP_X - base.width), view.width - KEEP_X);
  const top = Math.min(Math.max(base.top + y, 0), view.height - KEEP_Y);
  return { x: left - base.left, y: top - base.top };
}

/** An offset for a window opening again: all of it on screen, or its top left if it is larger. */
export function fitOffset(x: number, y: number, base: Box & { height: number }, view: View) {
  const left = Math.max(0, Math.min(base.left + x, view.width - base.width));
  const top = Math.max(0, Math.min(base.top + y, view.height - base.height));
  return { x: left - base.left, y: top - base.top };
}

/** The offset that shows a window whole, as near as it can be to where it was put (`wish`), whatever
 * offset it is drawn at now (`off`). */
export function refit(el: { getBoundingClientRect(): DOMRect }, off: { x: number; y: number }, wish: { x: number; y: number }, view: View) {
  const r = el.getBoundingClientRect();
  return fitOffset(wish.x, wish.y, { left: r.left - off.x, top: r.top - off.y, width: r.width, height: r.height }, view);
}

const CONTROLS = "button, input, select, textarea, label, a, [role=tab], [contenteditable]";

/** Whether a press here moves the window: anywhere on its bar but its controls. */
export function isHandleTarget(target: { closest(sel: string): unknown } | null): boolean {
  return !!target && typeof target.closest === "function" && !target.closest(CONTROLS);
}

/** Where each window was left, by name, while the app runs: it opens there again. */
const placed = new Map<string, { x: number; y: number }>();
/** Whether the user has moved a window (and not put it back with a double-click). */
export const isPlaced = (name: string): boolean => placed.has(name);

/** A window you move by its title bar. Spread `handle` on the bar and `style` on the window;
 * a double-click on the bar centres it. It is kept whole on screen as it opens, when the app's window
 * changes size, and on `fit()`. `pinned`: its own style says where it is, so that holds before it is
 * moved too; the others are centred until then. */
export function useMovable(name: string, pinned = false) {
  const [off, setOff] = useState(() => placed.get(name) ?? { x: 0, y: 0 });
  const box = useRef<HTMLElement | null>(null);
  const ref = useCallback((el: HTMLElement | null) => {
    box.current = el;
  }, []);
  const baseOf = (el: HTMLElement, o: { x: number; y: number }) => {
    const r = el.getBoundingClientRect();
    return { left: r.left - o.x, top: r.top - o.y, width: r.width, height: r.height };
  };
  const view = () => ({ width: window.innerWidth, height: window.innerHeight });
  const drawn = useRef(off);
  useLayoutEffect(() => {
    drawn.current = off;
  }, [off]);
  const fit = useCallback(() => {
    const el = box.current;
    if (!el || (!pinned && !placed.has(name))) return;
    const c = refit(el, drawn.current, placed.get(name) ?? { x: 0, y: 0 }, { width: window.innerWidth, height: window.innerHeight });
    if (c.x !== drawn.current.x || c.y !== drawn.current.y) setOff(c);
  }, [name, pinned]);
  // A window left partly off screen, or remembered from a larger one, opens whole.
  useLayoutEffect(fit, [fit]);
  useEffect(() => {
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [fit]);
  const onPointerDown = (e: ReactPointerEvent<HTMLElement>) => {
    const el = box.current;
    if (e.button !== 0 || !el || !isHandleTarget(e.target as Element)) return;
    e.preventDefault();
    const bar = e.currentTarget;
    bar.setPointerCapture(e.pointerId);
    const base = baseOf(el, off);
    const start = { px: e.clientX, py: e.clientY, ...off };
    const move = (m: PointerEvent) => {
      const next = clampOffset(start.x + m.clientX - start.px, start.y + m.clientY - start.py, base, view());
      placed.set(name, next);
      setOff(next);
    };
    const up = () => {
      bar.removeEventListener("pointermove", move);
      bar.removeEventListener("pointerup", up);
      bar.removeEventListener("pointercancel", up);
    };
    bar.addEventListener("pointermove", move);
    bar.addEventListener("pointerup", up);
    bar.addEventListener("pointercancel", up);
  };
  const onDoubleClick = (e: ReactMouseEvent<HTMLElement>) => {
    if (!isHandleTarget(e.target as Element)) return;
    placed.delete(name);
    setOff({ x: 0, y: 0 });
  };
  const style: CSSProperties | undefined = off.x || off.y ? { transform: `translate(${off.x}px, ${off.y}px)` } : undefined;
  return { ref, style, fit, handle: { onPointerDown, onDoubleClick, "data-handle": "" } };
}
