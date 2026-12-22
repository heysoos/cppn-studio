import { useCallback, useLayoutEffect, useRef, useState, type CSSProperties, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";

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

const CONTROLS = "button, input, select, textarea, label, a, [role=tab], [contenteditable]";

/** Whether a press here moves the window: anywhere on its bar but its controls. */
export function isHandleTarget(target: { closest(sel: string): unknown } | null): boolean {
  return !!target && typeof target.closest === "function" && !target.closest(CONTROLS);
}

/** Where each window was left, by name, while the app runs: it opens there again. */
const placed = new Map<string, { x: number; y: number }>();

/** A window you move by its title bar. Spread `handle` on the bar and `style` on the window;
 * a double-click on the bar centres it. */
export function useMovable(name: string) {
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
  // A window left partly off screen, or remembered from a larger one, opens whole.
  useLayoutEffect(() => {
    const el = box.current;
    if (!el || (!off.x && !off.y)) return;
    const c = fitOffset(off.x, off.y, baseOf(el, off), view());
    if (c.x !== off.x || c.y !== off.y) setOff(c);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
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
  return { ref, style, handle: { onPointerDown, onDoubleClick, "data-handle": "" } };
}
