// Dragging rows of the Layers panel: a press on a row that moves picks up the selected layers, a tag with their name
// follows the pointer, and letting go puts them where the line, or the lit group, shows. Esc drops nothing.
import { create } from "zustand";
import { newGestureId, useApp } from "../state/store";
import { landing, type Landing } from "./drop";
import { orderOf } from "./tree";

type RowDrag = { ids: string[]; tag: string; x: number; y: number; land: Landing | null };
export const useRowDrag = create<{ drag: RowDrag | null }>(() => ({ drag: null }));

/** How far (pixels) a press goes before it drags. */
const DRAG_AFTER = 5;
/** Near the top or bottom of the list a drag scrolls it: how near, and how fast at most (pixels a frame). */
const EDGE = 28;
const SCROLL = 12;

/** A press on a row, already selected (`alone`: it was one of several, and a click without a drag selects only it). */
export function pressRow(event: { clientX: number; clientY: number }, id: string, alone: boolean, list: HTMLElement): void {
  const from = { x: event.clientX, y: event.clientY };
  let at = from;
  let frame = 0;
  const landHere = (): Landing | null => {
    const { doc } = useApp.getState();
    const { drag } = useRowDrag.getState();
    const box = list.getBoundingClientRect();
    if (!doc || !drag || at.x < box.left - 40 || at.y < box.top - 40 || at.y > box.bottom + 40) return null; // let go elsewhere: nothing moves
    const rows = [...list.querySelectorAll<HTMLElement>(".layer-row")];
    const y = Math.min(Math.max(at.y, box.top), box.bottom);
    const row = rows.find((r) => y < r.getBoundingClientRect().bottom) ?? rows[rows.length - 1];
    if (!row) return null;
    const r = row.getBoundingClientRect();
    return landing(doc, drag.ids, row.dataset.id!, (y - r.top) / r.height, from.x - at.x);
  };
  const show = () => {
    const { drag } = useRowDrag.getState();
    if (drag) useRowDrag.setState({ drag: { ...drag, x: at.x, y: at.y, land: landHere() } });
  };
  const scroll = () => {
    frame = 0;
    const box = list.getBoundingClientRect();
    const by = at.y < box.top + EDGE ? (at.y - box.top - EDGE) / EDGE : at.y > box.bottom - EDGE ? (at.y - box.bottom + EDGE) / EDGE : 0;
    const was = list.scrollTop;
    list.scrollTop += Math.max(-1, Math.min(1, by)) * SCROLL;
    if (list.scrollTop === was) return;
    show();
    frame = requestAnimationFrame(scroll);
  };
  const onMove = (e: PointerEvent) => {
    if (!(e.buttons & 1)) return end(); // let go outside the window
    at = { x: e.clientX, y: e.clientY };
    const state = useApp.getState();
    if (!useRowDrag.getState().drag) {
      if (Math.hypot(at.x - from.x, at.y - from.y) < DRAG_AFTER || !state.doc || state.transforming) return;
      const order = orderOf(state.doc.layers);
      const ids = order.roots(state.selectedIds.includes(id) ? state.selectedIds : [id]).map((l) => l.id);
      if (!ids.length) return end();
      state.keepSelection();
      useRowDrag.setState({ drag: { ids, tag: ids.length > 1 ? `${ids.length} layers` : (order.byId.get(ids[0])?.name ?? ""), ...at, land: null } });
    }
    show();
    if (!frame) frame = requestAnimationFrame(scroll);
  };
  const onUp = () => {
    const { drag } = useRowDrag.getState();
    const land = drag && landHere(); // where it is now: the document may have changed under the pointer
    end();
    if (land) useApp.getState().sendCmd({ op: "move_layers", ids: drag!.ids, ...land.slot } as never, newGestureId());
    else if (!drag && alone) useApp.getState().select(id);
  };
  const onKey = (e: KeyboardEvent) => {
    if (!useRowDrag.getState().drag) return;
    if (["Shift", "Control", "Alt", "Meta"].includes(e.key)) return;
    e.preventDefault(); // every key waits for the drag to end; Esc ends it
    e.stopImmediatePropagation();
    if (e.key === "Escape") end();
  };
  const end = () => {
    cancelAnimationFrame(frame);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", end);
    window.removeEventListener("blur", end);
    window.removeEventListener("keydown", onKey, true);
    if (useRowDrag.getState().drag) useRowDrag.setState({ drag: null });
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", end);
  window.addEventListener("blur", end);
  window.addEventListener("keydown", onKey, true);
}
