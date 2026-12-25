// The canvas box (Ctrl+Alt+C) and the grid (Shift+G): what is open, and how they are set. Nothing here is part of the document.
import { create } from "zustand";
import type { Doc } from "../protocol";
import { fitView } from "../render/scheduler";
import { useApp } from "../state/store";
import type { Rect } from "./box";
import { nameOf, type Unit } from "./sizes";

/** near: round the pointer and the side that would move; all: everywhere. */
export type GridMode = "near" | "all" | "off";
export const GRID_MODES: GridMode[] = ["near", "all", "off"];
type Grids = { box: GridMode; view: GridMode };

type CanvasBoxState = {
  /** The box, in the canvas's pixels; null while it is not open. */
  rect: Rect | null;
  /** Applied: the command it went with, until the engine has answered it. */
  leaving: number | null;
  snap: boolean;
  /** Ctrl held: it snaps for as long. */
  held: boolean;
  unit: Unit;
  /** The box and the plain canvas each have their own. */
  grid: Grids;
};

const KEY = "cppn:canvas-grid";
const kept = (): Partial<{ grid: Grids; unit: Unit }> => {
  try {
    const got = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    const fine = (m: unknown): m is GridMode => GRID_MODES.includes(m as GridMode);
    return { ...(fine(got.grid?.box) && fine(got.grid?.view) ? { grid: got.grid } : {}), ...(got.unit === "in" || got.unit === "px" ? { unit: got.unit } : {}) };
  } catch {
    return {};
  }
};

export const useCanvasBox = create<CanvasBoxState>()(() => ({ rect: null, leaving: null, snap: false, held: false, unit: "in", grid: { box: "near", view: "off" }, ...kept() }));

const keep = () => {
  const { grid, unit } = useCanvasBox.getState();
  try {
    localStorage.setItem(KEY, JSON.stringify({ grid, unit }));
  } catch {
    // not kept: it is set again next time
  }
};

/** Open and still to be applied. */
export const boxOpen = (s = useCanvasBox.getState()): boolean => !!s.rect && s.leaving === null;
export const gridMode = (s = useCanvasBox.getState()): GridMode => s.grid[s.rect ? "box" : "view"];

export function setGrid(mode: GridMode): void {
  useCanvasBox.setState((s) => ({ grid: { ...s.grid, [s.rect ? "box" : "view"]: mode } }));
  keep();
}
export const cycleGrid = (): void => setGrid(GRID_MODES[(GRID_MODES.indexOf(gridMode()) + 1) % GRID_MODES.length]);

export function setUnit(unit: Unit): void {
  useCanvasBox.setState({ unit });
  keep();
}

const ROOMY = 0.65; // how much of a fitted view the canvas takes at the most as the box opens: the rest is room to drag out into

type View = ReturnType<typeof useApp.getState>["viewport"];
/** The view from before the box opened, and the one it opened with: unless that was changed, the first comes back. */
let views: { before: View; opened: View } | null = null;

function makeRoom(doc: Doc): void {
  const { viewport: before, viewSize, setViewport } = useApp.getState();
  views = null;
  if (!viewSize.width || !viewSize.height) return;
  const roomy = fitView(doc, viewSize.width, viewSize.height);
  if (before.zoom <= roomy.zoom * ROOMY) return;
  setViewport({ ...roomy, zoom: roomy.zoom * ROOMY });
  views = { before, opened: useApp.getState().viewport };
}

const pixelsOf = (unit: Unit, doc: Doc): number => (unit === "in" ? doc.canvas.dpi : 1);
/** Pixels in one of the unit the box counts in. */
export const perUnit = (doc: Doc, unit = useCanvasBox.getState().unit): number => pixelsOf(unit, doc);

export function openBox(): void {
  const { doc } = useApp.getState();
  if (!doc || useCanvasBox.getState().rect) return;
  const { width_px: w, height_px: h, dpi } = doc.canvas;
  const inches = [w / dpi, h / dpi].every((v) => Math.abs(v * 4 - Math.round(v * 4)) < 1e-6);
  // it counts in what the canvas looks to have been made in, else as it last did
  const unit = inches || nameOf(w / dpi, h / dpi, "in", dpi) ? "in" : nameOf(w, h, "px", 1) ? "px" : null;
  useCanvasBox.setState((s) => ({ rect: { x: 0, y: 0, w, h }, leaving: null, held: false, unit: unit ?? s.unit }));
  makeRoom(doc);
}

export function cancelBox(): void {
  useCanvasBox.setState({ rect: null, leaving: null, held: false });
  const { viewport, needsFit, setViewport } = useApp.getState();
  if (views && !needsFit && viewport === views.opened) setViewport(views.before);
  views = null;
}

/** The canvas becomes the box: one command, one undo step. */
export function applyBox(): void {
  const { rect } = useCanvasBox.getState();
  const { doc, sendCmd } = useApp.getState();
  if (!rect || !doc || !boxOpen()) return;
  const { width_px, height_px } = doc.canvas;
  if (rect.x === 0 && rect.y === 0 && rect.w === width_px && rect.h === height_px) return cancelBox();
  sendCmd({ op: "set_canvas", props: { width_px: rect.w, height_px: rect.h }, layers: "keep", offset: [rect.x, rect.y] });
  useCanvasBox.setState({ leaving: useApp.getState().lastSeq, held: false });
}

/** The canvas's shape and what it was cut from: when it changes under the box, the box is of another canvas. */
const shape = (doc: Doc | null) => (doc ? JSON.stringify([doc.canvas.width_px, doc.canvas.height_px, doc.canvas.dpi, doc.canvas.origin, doc.canvas.reach]) : "");
useApp.subscribe((now, was) => {
  const { rect, leaving } = useCanvasBox.getState();
  if (!rect) return;
  if (leaving !== null ? now.lastAck >= leaving : now.doc !== was.doc && shape(now.doc) !== shape(was.doc)) cancelBox();
  else if (now.project.path !== was.project.path) cancelBox();
});
