// The canvas box and the grid, over the canvas. The box (Ctrl+Alt+C) moves the canvas's edges and leaves the art
// where it is; nothing in the document changes until it is applied. The grid (Shift+G) shows with it or without.
import { useEffect, useRef } from "react";
import { describe, isTextEntry, space } from "../input/keys";
import { useApp } from "../state/store";
import { drag, handleAt, HANDLES, INSIDE, spot, type Mods, type Rect } from "./box";
import { sizeWords } from "./CanvasBoxBar";
import { drawStops, drawView, fog, type Look, type Pointer, type Screen } from "./draw";
import type { Landed } from "./sizes";
import { boxOpen, gridMode, perUnit, useCanvasBox } from "./state";
import { Surroundings } from "./surroundings";

const GRAB = 12; // screen pixels round a handle
const TRAIL_MS = 700;
const CORNERS = ["nwse-resize", "nesw-resize"];

type Held = { handle: number; from: Rect; at: [number, number]; on: Landed | null };

export function CanvasBox() {
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const open = useCanvasBox(boxOpen);

  useEffect(() => {
    const root = rootRef.current!;
    const canvas = canvasRef.current!;
    const wrap = root.parentElement!;
    const main = canvas.getContext("2d")!;
    const layer = () => document.createElement("canvas").getContext("2d")!;
    const [grid, mask] = [layer(), layer()];
    let held: Held | null = null;
    let pointer: Pointer = null;
    let mods: Mods = { keep: false, centre: false, snap: false };
    let trail: { x: number; y: number; t: number }[] = [];
    let [speed, near, all, pulse, swap] = [0, 0, 0, 0, 1];
    let side = 2; // the handle whose stops show: the one held, or the last near the pointer
    let [frame, last] = [0, 0];
    let look: (Look & Record<"well" | "bench" | "line" | "ink" | "dim" | "accent" | "checkA" | "checkB" | "strong", string>) | null = null;
    let lookOf = "";

    const readLook = () => {
      const theme = useApp.getState().theme;
      if (look && lookOf === theme) return look;
      const style = getComputedStyle(document.documentElement);
      const v = (name: string) => style.getPropertyValue(name).trim();
      lookOf = theme;
      const font = v("--font-ui");
      return (look = { grid: v("--c-grid"), edge: v("--c-grid-edge"), size: v("--c-grid-size"), font: `${v("--fs-small")} ${font}`, strong: `${v("--fw-strong")} ${v("--fs-title")} ${font}`, well: v("--c-well"), bench: v("--c-bench-2"), line: v("--c-line"), ink: v("--c-ink"), dim: v("--c-ink-dim"), accent: v("--c-accent"), checkA: v("--c-check-a"), checkB: v("--c-check-b") });
    };
    const screen = (): Screen | null => {
      const { doc, viewport: v, viewSize } = useApp.getState();
      if (!doc || !viewSize.width) return null;
      const { width_px: w, height_px: h } = doc.canvas;
      const scale = (v.zoom * 2) / h; // the canvas is 2 units tall
      return { scale, width: viewSize.width, height: viewSize.height, x: (p) => viewSize.width / 2 + (p - w / 2) * scale - v.cx * v.zoom, y: (p) => viewSize.height / 2 + (p - h / 2) * scale - v.cy * v.zoom };
    };
    const wake = () => {
      if (!frame) frame = requestAnimationFrame(paint);
    };
    const surroundings = new Surroundings(wake);

    /** What lies past the canvas, and the shade over all that is not in the box. */
    const paintOutside = (s: Screen, rect: Rect, w: number, h: number) => {
      const l = readLook();
      const { background } = useApp.getState().doc!.canvas;
      const [x0, y0, x1, y1] = [s.x(rect.x), s.y(rect.y), s.x(rect.x + rect.w), s.y(rect.y + rect.h)];
      const { still } = surroundings;
      main.save();
      main.beginPath();
      main.rect(0, 0, s.width, s.height);
      main.rect(s.x(0), s.y(0), w * s.scale, h * s.scale); // the canvas itself is drawn under this
      main.clip("evenodd");
      const under = still ? ([0, 0, s.width, s.height] as const) : ([x0, y0, x1 - x0, y1 - y0] as const); // until it comes, only the box has a ground
      main.fillStyle = background ?? checks(l, s.height);
      main.fillRect(...under);
      if (still) main.drawImage(still.picture, s.x(still.box.x), s.y(still.box.y), still.box.w * s.scale, still.box.h * s.scale);
      main.restore();
      main.beginPath();
      main.rect(0, 0, s.width, s.height);
      main.rect(x0, y0, x1 - x0, y1 - y0);
      main.fillStyle = l.well;
      main.globalAlpha = 0.8;
      main.fill("evenodd");
      main.globalAlpha = 1;
    };
    /** The checkerboard under what is clear, as the canvas has it (counted from the bottom left). */
    let board: { of: string; pattern: CanvasPattern } | null = null;
    const checks = (l: NonNullable<typeof look>, height: number): CanvasPattern => {
      if (board?.of !== lookOf) {
        const tile = layer();
        tile.canvas.width = tile.canvas.height = 16;
        for (const [x, y, colour] of [[0, 0, l.checkB], [8, 0, l.checkA], [0, 8, l.checkA], [8, 8, l.checkB]] as const) {
          tile.fillStyle = colour;
          tile.fillRect(x, y, 8, 8);
        }
        board = { of: lookOf, pattern: main.createPattern(tile.canvas, "repeat")! };
      }
      board.pattern.setTransform(new DOMMatrix().translate(0, height % 16));
      return board.pattern;
    };

    /** The size, by the pointer, on the canvas's side of it: the next stops are on the other. */
    const paintSize = (s: Screen, rect: Rect, on: boolean) => {
      if (!pointer || !held) return;
      const l = readLook();
      const { unit } = useCanvasBox.getState();
      const words = sizeWords(rect.w, rect.h, unit, perUnit(useApp.getState().doc!, unit));
      const sub = [words.name, words.ratio, words.pixels].filter(Boolean).join(" · ");
      main.font = l.strong;
      const first = main.measureText(words.size).width;
      main.font = l.font;
      const [w, h] = [Math.max(first, main.measureText(sub).width) + 20, sub ? 42 : 26];
      const [dx, dy] = held.handle === INSIDE ? [-1, -1] : HANDLES[held.handle];
      const beside = (d: number, size: number, centred: number) => (d > 0 ? -size - 22 : d < 0 ? 22 : centred);
      const x = Math.max(6, Math.min(s.width - w - 6, pointer[0] + beside(dx, w, -w / 2)));
      const y = Math.max(6, Math.min(s.height - h - 6, pointer[1] + beside(dy, h, 22)));
      main.globalAlpha = 0.96;
      main.fillStyle = l.bench;
      main.strokeStyle = on ? l.accent : l.line;
      main.lineWidth = 1;
      main.beginPath();
      main.roundRect(x, y, w, h, 5);
      main.fill();
      main.stroke();
      main.globalAlpha = 1;
      main.textBaseline = "middle";
      main.fillStyle = on ? l.accent : l.ink;
      main.font = l.strong;
      main.fillText(words.size, x + 10, y + 14);
      main.fillStyle = l.dim;
      main.font = l.font;
      main.fillText(sub, x + 10, y + 30);
    };

    const paint = (now: number) => {
      frame = 0;
      const dt = Math.min(100, now - last || 16);
      last = now;
      const { rect, leaving, unit } = useCanvasBox.getState();
      const { doc } = useApp.getState();
      const s = screen();
      const dpr = window.devicePixelRatio || 1;
      if (!s || !doc) return main.clearRect(0, 0, canvas.width, canvas.height);
      const [pw, ph] = [Math.round(s.width * dpr), Math.round(s.height * dpr)];
      for (const c of [main, grid, mask]) {
        if (c.canvas.width !== pw || c.canvas.height !== ph) [c.canvas.width, c.canvas.height] = [pw, ph];
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      main.clearRect(0, 0, s.width, s.height);
      const { width_px: w, height_px: h } = doc.canvas;
      const l = readLook();
      const per = perUnit(doc, unit);

      speed *= Math.exp(-dt / 160);
      pulse *= Math.exp(-dt / 130);
      trail = trail.filter((p) => now - p.t < TRAIL_MS);
      const mode = gridMode();
      const ease = 1 - Math.exp(-dt / 110);
      const [wantNear, wantAll] = [mode === "off" || leaving !== null ? 0 : held ? 1 : 0.75, mode === "all" ? 1 : 0];
      near += (wantNear - near) * ease;
      all += (wantAll - all) * ease;
      const settled = Math.abs(wantNear - near) < 0.005 && Math.abs(wantAll - all) < 0.005;
      if (settled) [near, all] = [wantNear, wantAll];

      if (rect) paintOutside(s, rect, w, h);
      if (near > 0.01) {
        grid.clearRect(0, 0, s.width, s.height);
        const box = rect ?? { x: 0, y: 0, w, h };
        const onScreen = { x: s.x(box.x), y: s.y(box.y), w: box.w * s.scale, h: box.h * s.scale };
        if (rect) {
          const next = held ? (held.handle === INSIDE ? side : held.handle) : pointer ? handleAt(onScreen, pointer[0], pointer[1]) : side;
          if (next !== side) [side, swap] = [next, 0.15];
          swap += (1 - swap) * (1 - Math.exp(-dt / 120));
          if (swap > 0.995) swap = 1;
          const from = held?.from ?? rect;
          drawStops(grid, s, l, dpr, { from, handle: side, centre: mods.centre, unit, per, all: all > 0.02, on: held?.on?.name, pointer });
        } else drawView(grid, s, l, unit, per, w, h);
        fog(grid, mask, s.width, s.height, { near, all, handle: rect ? side : null, dragging: !!held && held.handle !== INSIDE, pointer, trail: trail.map((p) => ({ ...p, age: (now - p.t) / TRAIL_MS })), speed: Math.min(1, speed / 1.2), box: onScreen });
        main.globalAlpha = rect ? swap : 1;
        main.drawImage(grid.canvas, 0, 0, s.width, s.height);
        main.globalAlpha = 1;
      }
      if (rect) {
        const on = !!held?.on && (held.on.on === "size" || held.on.on === "shape");
        const [x, y, bw, bh] = [s.x(rect.x), s.y(rect.y), rect.w * s.scale, rect.h * s.scale];
        main.strokeStyle = l.accent;
        if (pulse > 0.02) {
          main.globalAlpha = pulse * 0.6;
          main.lineWidth = 1 + 8 * pulse;
          main.strokeRect(x, y, bw, bh);
          main.globalAlpha = 1;
        }
        main.lineWidth = on ? 2 : 1;
        main.strokeRect(x, y, bw, bh);
        if (leaving === null)
          HANDLES.forEach((_, n) => {
            const [hx, hy] = spot({ x, y, w: bw, h: bh }, n);
            main.fillStyle = held?.handle === n ? l.accent : l.well;
            main.lineWidth = 1.5;
            main.beginPath();
            main.rect(hx - 4, hy - 4, 8, 8);
            main.fill();
            main.stroke();
          });
        paintSize(s, rect, on);
      }
      if (!settled || trail.length || speed > 0.02 || pulse > 0.02 || (rect && near > 0 && swap < 1)) wake();
    };

    const local = (e: PointerEvent): [number, number] => {
      const r = root.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    };
    const readMods = (e: { shiftKey: boolean; altKey: boolean; ctrlKey: boolean; metaKey?: boolean }) => {
      const ctrl = e.ctrlKey || !!e.metaKey;
      mods = { keep: e.shiftKey, centre: e.altKey, snap: ctrl || useCanvasBox.getState().snap };
      if (useCanvasBox.getState().held !== ctrl) useCanvasBox.setState({ held: ctrl });
    };
    const pull = () => {
      const s = screen();
      const { doc } = useApp.getState();
      if (!held || !pointer || !s || !doc) return;
      const { unit } = useCanvasBox.getState();
      const { rect, on } = drag(held.from, held.handle, (pointer[0] - held.at[0]) / s.scale, (pointer[1] - held.at[1]) / s.scale, mods, { unit, per: perUnit(doc, unit), scale: s.scale });
      const same = held.on && on && held.on.on === on.on && Math.abs(held.on.w - on.w) + Math.abs(held.on.h - on.h) < 1e-9;
      if (on && !same && (on.on === "size" || on.on === "shape")) pulse = 1;
      held.on = on;
      useCanvasBox.setState({ rect });
    };
    const over = (): { handle: number; inside: boolean } => {
      const s = screen();
      const { rect } = useCanvasBox.getState();
      if (!s || !rect || !pointer) return { handle: -1, inside: false };
      const b = { x: s.x(rect.x), y: s.y(rect.y), w: rect.w * s.scale, h: rect.h * s.scale };
      return { handle: handleAt(b, pointer[0], pointer[1], GRAB), inside: pointer[0] > b.x && pointer[0] < b.x + b.w && pointer[1] > b.y && pointer[1] < b.y + b.h };
    };
    const showCursor = () => {
      const { handle, inside } = held ? { handle: held.handle, inside: true } : over();
      root.style.cursor = panning() ? "inherit" : handle >= 0 ? (handle > 3 ? (handle % 2 ? "ew-resize" : "ns-resize") : CORNERS[handle % 2]) : inside ? "move" : "default";
    };
    const panning = () => space.held || useApp.getState().tool === "hand";

    // Hearing the pointer on the canvas's own element, the grid follows it with any tool.
    const onMove = (e: PointerEvent) => {
      if (gridMode() === "off" && !useCanvasBox.getState().rect) return void (pointer = null);
      const [at, now] = [local(e), performance.now()];
      if (pointer) {
        const d = Math.hypot(at[0] - pointer[0], at[1] - pointer[1]);
        speed = Math.max(speed * 0.8, d / Math.max(8, now - (trail.at(-1)?.t ?? now - 16)));
        trail.push({ x: pointer[0], y: pointer[1], t: now });
        if (trail.length > 40) trail.shift();
      }
      pointer = at;
      if (boxOpen()) {
        readMods(e);
        if (held) pull();
        showCursor();
      }
      wake();
    };
    const onLeave = () => {
      if (held) return;
      pointer = null;
      wake();
    };
    // The box's own presses stop here: no tool hears them. A pan goes on to the canvas.
    const onDown = (e: PointerEvent) => {
      if (!boxOpen() || e.button === 1 || panning()) return;
      e.stopPropagation();
      e.preventDefault();
      if (e.button !== 0) return;
      pointer = local(e);
      readMods(e);
      const { handle, inside } = over();
      if (handle < 0 && !inside) return;
      try {
        root.setPointerCapture(e.pointerId);
      } catch {
        // nothing to capture
      }
      held = { handle: handle < 0 ? INSIDE : handle, from: useCanvasBox.getState().rect!, at: pointer, on: null };
      showCursor();
      wake();
    };
    const onUp = (e: PointerEvent) => {
      if (!held) return;
      e.stopPropagation();
      held = null;
      showCursor();
      wake();
    };
    const hush = (e: Event) => boxOpen() && e.stopPropagation(); // a double click edits no text under the box
    const onOver = (e: Event) => boxOpen() && !panning() && e.stopPropagation(); // nor does the tool show itself there
    const onKey = (e: KeyboardEvent) => {
      if (!boxOpen()) return;
      const focused = describe(e.target);
      if (focused && isTextEntry(focused)) return;
      if (e.key === "Alt") e.preventDefault(); // the browser's menu would take the keys
      readMods(e);
      if (held) pull();
      showCursor();
      wake();
    };
    const onBlur = () => {
      mods = { keep: false, centre: false, snap: useCanvasBox.getState().snap };
      if (useCanvasBox.getState().held) useCanvasBox.setState({ held: false });
    };

    /** Asks for the art past the canvas, for the view as it is. */
    const askOutside = () => {
      const s = screen();
      const { doc, renderKeys, maskKeys, training } = useApp.getState();
      if (!s || !doc || !boxOpen()) return;
      const view = { x: -s.x(0) / s.scale, y: -s.y(0) / s.scale, w: s.width / s.scale, h: s.height / s.scale };
      const looks = doc.layers.map((l) => ({ ...l, train: undefined, net: undefined, trained_steps: undefined }));
      surroundings.want(view, s.scale * (window.devicePixelRatio || 1), JSON.stringify([doc.canvas, looks, training ? null : [renderKeys, maskKeys]])); // a run changes its layer many times a second: drawn anew when it ends
    };
    const offApp = useApp.subscribe((now, was) => {
      if (now.viewport === was.viewport && now.viewSize === was.viewSize && now.doc === was.doc && now.theme === was.theme && now.renderKeys === was.renderKeys && now.training === was.training && now.tool === was.tool) return;
      askOutside();
      if (useCanvasBox.getState().rect || gridMode() !== "off") wake();
    });
    const offBox = useCanvasBox.subscribe((now, was) => {
      if (!now.rect && was.rect) {
        held = null;
        surroundings.drop();
        root.style.cursor = "";
      }
      if (now.rect && !was.rect) {
        side = 2;
        askOutside();
      }
      if (now.snap !== was.snap) mods = { ...mods, snap: now.snap || now.held };
      wake();
    });

    wrap.addEventListener("pointermove", onMove, true);
    wrap.addEventListener("pointerleave", onLeave);
    root.addEventListener("pointerdown", onDown);
    root.addEventListener("pointerup", onUp);
    root.addEventListener("pointercancel", onUp);
    root.addEventListener("pointermove", onOver);
    root.addEventListener("dblclick", hush);
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    window.addEventListener("blur", onBlur);
    wake();
    return () => {
      offApp();
      offBox();
      surroundings.drop();
      cancelAnimationFrame(frame);
      wrap.removeEventListener("pointermove", onMove, true);
      wrap.removeEventListener("pointerleave", onLeave);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  return (
    <div ref={rootRef} className="canvas-box" data-open={open || undefined}>
      <canvas ref={canvasRef} />
    </div>
  );
}
