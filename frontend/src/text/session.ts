// Typing into a text layer on the canvas: which layer is being edited, the caret and selection,
// and the settings new text starts with. Every change while editing goes to the engine as
// set_text under the editing session's one gesture, so a whole edit is one undo step.
import { create } from "zustand";
import type { TextLayer, TextProps, Transform } from "../protocol";
import { newGestureId, useApp } from "../state/store";
import { caret, lengthOf, type Selection } from "./editing";
import { isText, newTextId, TEXT_DEFAULTS } from "./model";
import { noteTextChange, setPreviewEditing } from "./preview";
import { bakeScale } from "./shape";

/** The character settings carried from one text layer to the next. */
export type CharSettings = Omit<TextProps, "text" | "box">;
const CHAR_KEYS = Object.keys(TEXT_DEFAULTS).filter((k) => k !== "text" && k !== "box") as (keyof CharSettings)[];

export type Editing = {
  id: string;
  sel: Selection;
  gesture: string;
  /** Made by this edit: left empty, it is taken away again. */
  fresh: boolean;
  /** Where Up and Down aim, in text pixels, while they are pressed in a row. */
  goalX: number | null;
};

type TextEditState = {
  editing: Editing | null;
  defaults: Partial<CharSettings>;
  setSel: (sel: Selection, goalX?: number | null) => void;
  setDefaults: (patch: Partial<CharSettings>) => void;
};

export const useTextEdit = create<TextEditState>()((set) => ({
  editing: null,
  defaults: {},
  setSel: (sel, goalX = null) => set((s) => (s.editing ? { editing: { ...s.editing, sel, goalX } } : {})),
  setDefaults: (patch) => set((s) => ({ defaults: { ...s.defaults, ...patch } })),
}));

// the canvas draws the layer being typed into itself, for as long as the edit lasts
useTextEdit.subscribe((s, p) => {
  if (s.editing?.id !== p.editing?.id) setPreviewEditing(s.editing?.id ?? null);
});

// another tool ends the edit: its bar, highlighted text and paragraph box close with it
useApp.subscribe((s, p) => {
  if (s.tool !== p.tool && s.tool !== "text") commitText();
});

export function editingLayer(): TextLayer | null {
  const id = useTextEdit.getState().editing?.id;
  const layer = useApp.getState().doc?.layers.find((l) => l.id === id);
  return isText(layer) ? layer : null;
}

/** Change a text layer. While it is being edited the change joins the edit's undo step. */
export function setText(id: string, props: Partial<TextProps>, gesture?: string): void {
  const editing = useTextEdit.getState().editing;
  const app = useApp.getState();
  app.sendCmd({ op: "set_text", id, props }, editing?.id === id ? editing.gesture : gesture);
  noteTextChange(id, useApp.getState().lastSeq);
  const chars = Object.fromEntries(Object.entries(props).filter(([k]) => (CHAR_KEYS as string[]).includes(k)));
  if (Object.keys(chars).length) useTextEdit.getState().setDefaults(chars);
}

/** Start a new text layer and type into it: point text at a point, or paragraph text in a box. */
export function startText(transform: Transform, box: [number, number] | null): string {
  const app = useApp.getState();
  const { defaults } = useTextEdit.getState();
  const id = newTextId();
  const gesture = newGestureId();
  const above = app.selectedId ?? undefined;
  app.sendCmd({ op: "add_text", id, props: { color: app.brush.colour, ...defaults, text: "", box }, transform, ...(above && { above }) }, gesture);
  app.select(id);
  useTextEdit.setState({ editing: { id, sel: caret(0), gesture, fresh: true, goalX: null } });
  return id;
}

/** Type into an existing text layer, with the caret (or selection) given. */
export function editText(layer: TextLayer, sel?: Selection): void {
  const current = useTextEdit.getState().editing;
  if (current?.id === layer.id) {
    if (sel) useTextEdit.getState().setSel(sel);
    return;
  }
  if (current) commitText();
  useApp.getState().select(layer.id);
  useTextEdit.setState({ editing: { id: layer.id, sel: sel ?? { anchor: 0, focus: lengthOf(layer.text) }, gesture: newGestureId(), fresh: false, goalX: null } });
}

/** Type into a text layer from any tool: the Type tool is picked first, so the edit and its bar
 *  belong to it and stay with it (undo, redo, Esc) whatever tool was picked before. */
export function typeInto(layer: TextLayer, sel?: Selection): void {
  useApp.getState().setTool("text");
  editText(layer, sel);
}

/** Stop editing, keeping what was typed. A new layer left empty is taken away (no undo step). */
export function commitText(): void {
  const editing = useTextEdit.getState().editing;
  if (!editing) return;
  useTextEdit.setState({ editing: null });
  const layer = useApp.getState().doc?.layers.find((l) => l.id === editing.id);
  if (isText(layer) && editing.fresh && !layer.text.trim()) useApp.getState().sendCmd({ op: "remove_layer", id: layer.id }, editing.gesture);
}

/** The text being edited changed: send it, with where the caret is now. */
export function typeText(text: string, sel: Selection): void {
  const editing = useTextEdit.getState().editing;
  const layer = editingLayer();
  if (!editing || !layer) return;
  useTextEdit.getState().setSel(sel);
  if (text !== layer.text) setText(layer.id, { text });
}

/** Text layers scaled by their transform (the transform box) get the scale moved
 * into their type, so the Character bar shows the real size: the picture does not change. */
export function bakeTextScales(ids: string[], gesture: string): void {
  for (const id of ids) {
    const app = useApp.getState();
    const layer = app.doc?.layers.find((l) => l.id === id);
    if (!isText(layer)) continue;
    const out = bakeScale(layer);
    if (!out) continue;
    app.sendCmd({ op: "set_text", id, props: out.props }, gesture);
    app.sendCmd({ op: "set_layer", id, props: { transform: { scale_x: out.transform.scale_x, scale_y: out.transform.scale_y } } }, gesture);
  }
}

// the transform box bakes when it is done with (Enter), as one step with what it did; after Esc
// every layer is back where it started and nothing is baked
useApp.subscribe((s, p) => {
  if (!p.transforming || s.transforming || !p.transformEdit) return;
  const changed = p.transformEdit.starts.filter((start) => {
    const now = s.doc?.layers.find((l) => l.id === start.id)?.transform;
    return now && (now.scale_x !== start.transform.scale_x || now.scale_y !== start.transform.scale_y);
  });
  bakeTextScales(changed.map((c) => c.id), p.transformEdit.gesture);
});
