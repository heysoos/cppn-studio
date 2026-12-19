// The Type tool on the canvas: click for point text, drag for a paragraph box, click into text to
// edit it; the caret, the selection and the box's handles while typing. Keys go to a hidden text
// field, so the app's shortcuts stay out of the way.
import { useEffect, useRef, useState } from "react";
import type { Affine, TextLayer, TextProps } from "../protocol";
import { apply, sizeOf } from "../gl/affine";
import { layerBox, type Box } from "../transformBox";
import { redo, undo } from "../actions";
import { newGestureId, selectedLayer, useApp } from "../state/store";
import { helpAttrs } from "../kit/help";
import { describe as describeTarget, isTextEntry } from "../input/keys";
import { caret, caretPoint, highlights, hit, lineAt, ordered, replace, selected, wordAt, type Selection } from "./editing";
import { fontState, loadFontList, metricsOf, readyFace, resolveFace, useFonts } from "./fonts";
import { boxFromDrag, docToText, textExtent, textToScreen, unitOf } from "./geometry";
import { textKey } from "./keys";
import { layoutText, type Layout } from "./layout";
import { isText } from "./model";
import { commitText, editingLayer, editText, startText, typeText, useTextEdit } from "./session";
import { noteTextChange } from "./preview";
import { handlePoints, movedTo, reshapeBox, scaled, scaleFactor } from "./shape";

/** A text layer's layout, once its face's measurements are here (null until then). */
export function layoutOf(layer: TextLayer, dpi: number): Layout | null {
  const list = fontState().list;
  if (!list) {
    void loadFontList();
    return null;
  }
  const { face } = resolveFace(list, layer.font, layer.style);
  if (!face) return null;
  const m = metricsOf(face.id);
  if (!m) {
    void readyFace(face.id);
    return null;
  }
  return layoutText(layer, m, dpi);
}

export function useTextLayout(layer: TextLayer | null): Layout | null {
  useFonts(); // drawn again when a face arrives
  const dpi = useApp((s) => s.doc?.canvas.dpi ?? 72);
  return layer ? layoutOf(layer, dpi) : null;
}

/** The transform box of a text layer: around its text (or its paragraph box). */
export function textBox(layer: TextLayer, ready: () => void): Box | null {
  const doc = useApp.getState().doc;
  if (!doc) return null;
  const lay = layoutOf(layer, doc.canvas.dpi);
  if (!lay) {
    void loadFontList().then(ready);
    return null;
  }
  const reach = layer.stroke_position === "center" ? layer.stroke_width / 2 : layer.stroke_position === "outside" ? layer.stroke_width : 0;
  const [x0, y0, x1, y1] = lay.bounds;
  const pad = layer.box ? 0 : reach;
  return layerBox(layer.transform, doc.canvas.width_px / doc.canvas.height_px, textExtent([x0 - pad, y0 - pad, Math.max(x1, x0 + 1) + pad, y1 + pad], unitOf(doc.canvas)));
}

/** The topmost shown text layer with text (or its box) under a document point, and the place hit. */
function textAt(x: number, y: number, slack: number): { layer: TextLayer; lay: Layout; place: number } | null {
  const doc = useApp.getState().doc;
  if (!doc) return null;
  for (const layer of [...doc.layers].reverse()) {
    if (!isText(layer) || !layer.visible || layer.target) continue;
    const lay = layoutOf(layer, doc.canvas.dpi);
    if (!lay) continue;
    const unit = unitOf(doc.canvas);
    const [tx, ty] = apply(docToText(layer.transform, unit), x, y);
    const s = (slack * unit) / sizeOf(layer.transform);
    const [x0, y0, x1, y1] = lay.bounds;
    if (tx >= x0 - s && tx <= x1 + s && ty >= y0 - s && ty <= y1 + s) return { layer, lay, place: hit(lay, tx, ty) };
  }
  return null;
}

const HANDLE_PX = 8; // as the transform box
const CLICK_PX = 4;

type Drag =
  | { kind: "new"; from: [number, number]; to: [number, number]; sx: number; sy: number }
  | { kind: "select"; anchor: number; lay: Layout; word: boolean }
  | { kind: "handle"; id: string; handle: number; start: [number, number]; from: TextLayer; ext: Ext; gesture: string };
type Ext = [number, number, number, number];

/** The handles' frame in text pixels: the paragraph box, or the point text's extent. */
const extentOf = (layer: TextLayer, lay: Layout): Ext => (layer.box ? [0, 0, layer.box[0], layer.box[1]] : lay.bounds);
/** A point text layer's handles scale it; a paragraph box's reshape it, or scale it with Ctrl. */
const scalesBy = (layer: TextLayer, ctrl: boolean) => !layer.box || ctrl;

export function TextOverlay() {
  const tool = useApp((s) => s.tool);
  const doc = useApp((s) => s.doc);
  const viewport = useApp((s) => s.viewport);
  const viewSize = useApp((s) => s.viewSize);
  const editing = useTextEdit((s) => s.editing);
  const editLayer = doc?.layers.find((l) => l.id === editing?.id);
  const layer = isText(editLayer) ? editLayer : null;
  const lay = useTextLayout(layer);
  const input = useRef<HTMLTextAreaElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);
  const [draft, setDraft] = useState<[[number, number], [number, number]] | null>(null);
  const space = useRef(false);
  const composing = useRef(false);
  const active = tool === "text" || !!editing;
  // with the Move tool a paragraph layer shows its box, faintly, with handles to reshape it
  const transforming = useApp((s) => s.transforming);
  const picked = useApp((s) => (s.selectedIds.length === 1 ? selectedLayer(s) : null));
  const boxed = !editing && tool === "move" && !transforming && isText(picked) && picked.visible && picked.box ? picked : null;
  const boxedLay = useTextLayout(boxed);
  const [ctrl, setCtrl] = useState(false);

  // the layer being edited may go away (undo, delete): the edit ends with it
  useEffect(() => {
    if (editing && doc && !layer) useTextEdit.setState({ editing: null });
  }, [editing, doc, layer]);
  // a new edit takes the keyboard
  useEffect(() => {
    if (editing) input.current?.focus({ preventScroll: true });
  }, [editing?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  // another tool ends the edit (but not one picked by a double-click into the text)
  useEffect(() => {
    if (tool !== "text" && tool !== "move") commitText();
  }, [tool]);

  useEffect(() => {
    // keys pressed while the edit is on but focus sits on some other control (after using the
    // character bar) still go to the text, never to the canvas's shortcuts
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && !useTextEdit.getState().editing) space.current = e.type === "keydown";
      if (e.type !== "keydown" || !useTextEdit.getState().editing) return;
      const focused = describeTarget(e.target);
      if ((focused && isTextEntry(focused)) || (e.target as HTMLElement | null)?.closest?.("[role=dialog]")) return;
      const field = input.current;
      if (!field) return;
      e.stopPropagation();
      field.focus({ preventScroll: true });
      if (e.key.length !== 1 || e.ctrlKey || e.metaKey) onKeyDown(e);
    };
    const onBlur = () => (space.current = false);
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("keyup", onKey, true);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("keyup", onKey, true);
      window.removeEventListener("blur", onBlur);
    };
  });

  // Ctrl turns reshaping handles into scaling ones: their cursor says so
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => setCtrl(e.ctrlKey);
    const onBlur = () => setCtrl(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  // double-click text with the move tool (or the Type tool) to edit it
  useEffect(() => {
    const wrap = root.current?.parentElement;
    if (!wrap) return;
    const onDouble = (e: MouseEvent) => {
      const state = useApp.getState();
      if (state.tool !== "move" || useTextEdit.getState().editing || (e.target as Element | null)?.closest?.(".text-hit")) return;
      const [x, y] = toDoc(e);
      const found = textAt(x, y, 6 / state.viewport.zoom);
      if (found) editText(found.layer, caret(found.place));
    };
    wrap.addEventListener("dblclick", onDouble);
    return () => wrap.removeEventListener("dblclick", onDouble);
  }, []);

  const toDoc = (e: { clientX: number; clientY: number }): [number, number] => {
    const rect = root.current!.getBoundingClientRect();
    const { viewport: v } = useApp.getState();
    return [v.cx + (e.clientX - rect.left - rect.width / 2) / v.zoom, v.cy + (e.clientY - rect.top - rect.height / 2) / v.zoom];
  };
  const unit = doc ? unitOf(doc.canvas) : 1;
  const screen: Affine | null = layer ? textToScreen(layer.transform, unit, viewport, viewSize) : null;

  function onKeyDown(e: KeyboardEvent | React.KeyboardEvent) {
    const ed = useTextEdit.getState().editing;
    const current = editingLayer();
    if (!ed || !current || composing.current) return;
    const l = layoutOf(current, useApp.getState().doc!.canvas.dpi);
    if (!l) return;
    const result = textKey(e.key, { shift: e.shiftKey, mod: e.ctrlKey || e.metaKey }, current.text, ed.sel, l, ed.goalX);
    if (!result) return;
    e.preventDefault();
    if ("end" in result) {
      commitText();
      if (result.end === "undo") undo();
      if (result.end === "redo") redo();
      return;
    }
    if (result.text !== current.text) typeText(result.text, result.sel);
    useTextEdit.getState().setSel(result.sel, result.goalX);
  }

  const insert = (typed: string) => {
    const ed = useTextEdit.getState().editing;
    const current = editingLayer();
    if (!ed || !current || !typed) return;
    const done = replace(current.text, ed.sel, typed);
    typeText(done.text, done.sel);
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button === 1 || space.current || e.button !== 0) return; // the canvas pans
    e.stopPropagation();
    e.preventDefault();
    const state = useApp.getState();
    const [x, y] = toDoc(e);
    const slack = 6 / state.viewport.zoom;
    root.current!.setPointerCapture(e.pointerId);
    const ed = useTextEdit.getState().editing;
    if (ed && layer && lay) {
      const [tx, ty] = apply(docToText(layer.transform, unit), x, y);
      const s = (slack * unit) / sizeOf(layer.transform);
      const [x0, y0, x1, y1] = lay.bounds;
      if (tx >= x0 - s && tx <= x1 + s && ty >= y0 - s && ty <= y1 + s) {
        input.current?.focus({ preventScroll: true });
        const place = hit(lay, tx, ty);
        let sel: Selection = e.shiftKey ? { anchor: ed.sel.anchor, focus: place } : caret(place);
        if (e.detail === 2) sel = wordAt(layer.text, place);
        if (e.detail >= 3) sel = lineAt(lay, place);
        useTextEdit.getState().setSel(sel);
        drag.current = { kind: "select", anchor: sel.anchor, lay, word: e.detail === 2 };
        return;
      }
      commitText(); // a click outside the text ends the edit
      drag.current = null;
      return;
    }
    if (state.tool !== "text") return;
    const found = textAt(x, y, slack);
    if (found) {
      editText(found.layer, caret(found.place));
      drag.current = { kind: "select", anchor: found.place, lay: found.lay, word: false };
      return;
    }
    drag.current = { kind: "new", from: [x, y], to: [x, y], sx: e.clientX, sy: e.clientY };
    setDraft([[x, y], [x, y]]);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const [x, y] = toDoc(e);
    if (d.kind === "new") {
      d.to = [x, y];
      setDraft([d.from, d.to]);
    } else if (d.kind === "select") {
      const current = editingLayer();
      if (!current) return;
      const [tx, ty] = apply(docToText(current.transform, unit), x, y);
      const place = hit(d.lay, tx, ty);
      if (d.word) {
        const a = wordAt(current.text, d.anchor);
        const b = wordAt(current.text, place);
        useTextEdit.getState().setSel(place >= d.anchor ? { anchor: Math.min(a.anchor, b.anchor), focus: Math.max(a.focus, b.focus) } : { anchor: Math.max(a.focus, b.focus), focus: Math.min(a.anchor, b.anchor) });
      } else useTextEdit.getState().setSel({ anchor: d.anchor, focus: place });
    } else if (d.kind === "handle") {
      // in the layer's frame as it was when grabbed: every move starts again from there
      const from = d.from;
      const toText = docToText(from.transform, unit);
      const [sx, sy] = apply(toText, ...d.start);
      const [cx, cy] = apply(toText, x, y);
      const [dx, dy] = [cx - sx, cy - sy];
      const kept: Partial<TextProps> = { size: from.size, leading: from.leading, box: from.box, stroke_width: from.stroke_width, baseline: from.baseline };
      let props: Partial<TextProps>;
      let transform: TextLayer["transform"];
      if (scalesBy(from, e.ctrlKey)) {
        const { s, anchor } = scaleFactor(d.handle, d.ext, dx, dy, e.altKey);
        const out = scaled(from, s, anchor, unit);
        [props, transform] = [{ ...kept, ...out.props }, out.transform];
      } else {
        const r = reshapeBox(d.handle, from.box!, dx, dy, { shift: e.shiftKey, alt: e.altKey });
        [props, transform] = [{ ...kept, box: r.box }, movedTo(from.transform, unit, ...r.at)];
      }
      const app = useApp.getState();
      app.sendCmd({ op: "set_text", id: d.id, props }, d.gesture);
      noteTextChange(d.id, useApp.getState().lastSeq);
      app.sendCmd({ op: "set_layer", id: d.id, props: { transform } }, d.gesture);
    }
  };

  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (root.current?.hasPointerCapture(e.pointerId)) root.current.releasePointerCapture(e.pointerId);
    if (d?.kind === "handle") useApp.getState().endGesture();
    if (!d || d.kind !== "new") return;
    setDraft(null);
    const state = useApp.getState();
    if (!state.doc) return;
    const u = unitOf(state.doc.canvas);
    if (Math.hypot(e.clientX - d.sx, e.clientY - d.sy) < CLICK_PX) startText({ tx: d.from[0], ty: d.from[1], rotation: 0, scale_x: 1, scale_y: 1 }, null);
    else {
      const made = boxFromDrag(d.from, d.to, u);
      startText(made.transform, made.box);
    }
    requestAnimationFrame(() => input.current?.focus({ preventScroll: true }));
  };

  /** A press on a handle of `target`: reshape or scale it (one undo step, or the edit's). */
  const grab = (e: React.PointerEvent, target: TextLayer, tlay: Layout, handle: number) => {
    if (e.button !== 0 || space.current) return;
    e.stopPropagation();
    e.preventDefault();
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    const ed = useTextEdit.getState().editing;
    drag.current = { kind: "handle", id: target.id, handle, start: toDoc(e), from: target, ext: extentOf(target, tlay), gesture: ed?.id === target.id ? ed.gesture : newGestureId() };
    useApp.getState().beginGesture();
  };
  /** Double-click a box's handle: the box grows or shrinks to show every line. */
  const fit = (target: TextLayer, tlay: Layout) => {
    if (!target.box || Math.abs(target.box[1] - tlay.fit) < 1e-6) return;
    const ed = useTextEdit.getState().editing;
    useApp.getState().sendCmd({ op: "set_text", id: target.id, props: { box: [target.box[0], tlay.fit] } }, ed?.id === target.id ? ed.gesture : undefined);
    noteTextChange(target.id, useApp.getState().lastSeq);
  };

  if (!doc) return null;
  const toScreen = (x: number, y: number) => [(x - viewport.cx) * viewport.zoom + viewSize.width / 2, (y - viewport.cy) * viewport.zoom + viewSize.height / 2];
  const marks = editing && layer && lay && screen ? <EditMarks layer={layer} lay={lay} sel={editing.sel} screen={screen} /> : null;
  const shapeLayer = editing ? layer : boxed;
  const shapeLay = editing ? lay : boxedLay;
  const shapeMarks =
    shapeLayer && shapeLay && (shapeLayer.box || shapeLay.lines.some((l) => l.width > 0)) ? (
      <ShapeMarks
        layer={shapeLayer}
        lay={shapeLay}
        screen={textToScreen(shapeLayer.transform, unit, viewport, viewSize)}
        faint={!editing}
        scaling={scalesBy(shapeLayer, ctrl)}
        onGrab={(e, h) => grab(e, shapeLayer, shapeLay, h)}
        onFit={() => fit(shapeLayer, shapeLay)}
      />
    ) : null;
  const caretAt = editing && lay && screen ? apply(screen, caretPoint(lay, editing.sel.focus).x, caretPoint(lay, editing.sel.focus).y) : null;

  return (
    <div
      ref={root}
      className="text-overlay"
      data-active={active || undefined}
      data-editing={editing ? true : undefined}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    >
      {draft &&
        (() => {
          const [a, b] = [toScreen(...draft[0]), toScreen(...draft[1])];
          return (
            <svg className="text-marks">
              <rect className="text-draft" x={Math.min(a[0], b[0])} y={Math.min(a[1], b[1])} width={Math.abs(b[0] - a[0])} height={Math.abs(b[1] - a[1])} />
            </svg>
          );
        })()}
      {marks}
      {shapeMarks}
      {editing && (
        <textarea
          ref={input}
          className="text-input"
          aria-label="Type"
          spellCheck={false}
          autoComplete="off"
          style={caretAt ? { left: caretAt[0], top: caretAt[1] } : undefined}
          onKeyDown={(e) => {
            e.stopPropagation();
            onKeyDown(e);
          }}
          onCompositionStart={() => (composing.current = true)}
          onCompositionEnd={(e) => {
            composing.current = false;
            insert(e.currentTarget.value);
            e.currentTarget.value = "";
          }}
          onInput={(e) => {
            if (composing.current) return;
            insert(e.currentTarget.value);
            e.currentTarget.value = "";
          }}
          onCopy={(e) => {
            const current = editingLayer();
            if (!current) return;
            e.preventDefault();
            e.clipboardData.setData("text/plain", selected(current.text, useTextEdit.getState().editing!.sel));
          }}
          onCut={(e) => {
            const current = editingLayer();
            const ed = useTextEdit.getState().editing;
            if (!current || !ed) return;
            e.preventDefault();
            e.clipboardData.setData("text/plain", selected(current.text, ed.sel));
            const done = replace(current.text, ed.sel, "");
            typeText(done.text, done.sel);
          }}
          onPaste={(e) => {
            e.preventDefault();
            insert(e.clipboardData.getData("text/plain"));
          }}
        />
      )}
    </div>
  );
}

/** The caret (blinking) and the selection. */
function EditMarks({ layer, lay, sel, screen }: { layer: TextLayer; lay: Layout; sel: Selection; screen: Affine }) {
  const matrix = `matrix(${screen.join(",")})`;
  const at = caretPoint(lay, sel.focus);
  const [a, b] = ordered(sel);
  // the caret restarts its blink whenever it moves
  const blink = `${sel.anchor}-${sel.focus}-${layer.text.length}`;
  return (
    <svg className="text-marks">
      <g transform={matrix}>
        {highlights(lay, sel).map(([x0, x1, y], i) => (
          <rect key={i} className="text-selection" x={Math.min(x0, x1)} y={y - lay.ascent} width={Math.max(Math.abs(x1 - x0), 0.5)} height={lay.ascent + lay.descent} />
        ))}
        {a === b && <line key={blink} className="text-caret" x1={at.x} y1={at.y - lay.ascent} x2={at.x} y2={at.y + lay.descent} vectorEffect="non-scaling-stroke" />}
      </g>
    </svg>
  );
}

const RESIZE = ["ew-resize", "nwse-resize", "ns-resize", "nesw-resize"];
const BOX_HELP = "Resize the box: the text reflows, its size stays. A + on the corner: some lines are hidden below the box.";
const BOX_KEYS = "Drag reshapes · Shift keeps proportions · Alt from the centre · Ctrl+drag scales everything · double-click fits the height";
const POINT_HELP = "Scale the type: glyphs and stroke together.";
const POINT_KEYS = "Drag scales · Alt from the centre";

/** A text layer's frame and its handles: the paragraph box (faint unless typing), or a light
 * outline round point text. A box too short for its text shows a + on its bottom-right handle. */
function ShapeMarks({ layer, lay, screen, faint, scaling, onGrab, onFit }: { layer: TextLayer; lay: Layout; screen: Affine; faint: boolean; scaling: boolean; onGrab: (e: React.PointerEvent, handle: number) => void; onFit: () => void }) {
  const ext = extentOf(layer, lay);
  const pts = handlePoints(ext).map(([x, y]) => apply(screen, x, y));
  const centre = apply(screen, (ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2);
  const over = !!layer.box && lay.overflow;
  const cursor = (x: number, y: number) => {
    if (scaling) return "zoom-in";
    const angle = Math.atan2(y - centre[1], x - centre[0]);
    return RESIZE[((Math.round(angle / (Math.PI / 4)) % 4) + 4) % 4];
  };
  const help = layer.box ? helpAttrs("Text box", BOX_HELP, BOX_KEYS) : helpAttrs("Point text", POINT_HELP, POINT_KEYS);
  const hit = HANDLE_PX + 6;
  return (
    <svg className="text-marks" data-faint={faint || undefined}>
      <g transform={`matrix(${screen.join(",")})`}>
        <rect className={layer.box ? "text-box" : "text-extent"} x={ext[0]} y={ext[1]} width={ext[2] - ext[0]} height={ext[3] - ext[1]} vectorEffect="non-scaling-stroke" />
      </g>
      {pts.map(([x, y], i) => {
        const big = over && i === 2;
        const size = big ? HANDLE_PX + 6 : HANDLE_PX;
        return (
          <g key={i}>
            <rect className="text-handle" data-over={big || undefined} x={x - size / 2} y={y - size / 2} width={size} height={size} />
            {big && <path className="text-over" d={`M${x - 4} ${y}H${x + 4}M${x} ${y - 4}V${y + 4}`} />}
            <rect className="text-hit" x={x - hit / 2} y={y - hit / 2} width={hit} height={hit} style={{ cursor: cursor(x, y) }} onPointerDown={(e) => onGrab(e, i)} onDoubleClick={onFit} {...help} />
          </g>
        );
      })}
    </svg>
  );
}
