// The Effects tab: the layer's effects as a chain of numbered steps, read like text, then the
// selected step's settings.
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { CurveEditor, LevelsRow } from "../components/CurveEditor";
import { HueWheel } from "../components/HueWheel";
import { fxMarkerProps } from "../components/LayersPanel";
import { histogram } from "../gl/curves";
import { helpAttrs, Setting } from "../kit";
import { useWidth } from "../kit/useWidth";
import { onFrame, send as sendMessage } from "../net/socket";
import { DEFAULT_TRAIN, type Command, type CurveChannel, type CurvePoint, type Curves, type Effect, type EffectParam, type EffectSpec, type Layer, type Levels, type PlaceExampleMessage, type Transform } from "../protocol";
import { apply, localAffine, placeAffine } from "../gl/affine";
import { drawOwnLook, lookKey, ownLook, rawPicture, stackFor, type Look, type RawPicture } from "../render/ownLook";
import { LAYER, type Channel } from "../settings/layer";
import { canvasRect, pictureRegion } from "../render/scheduler";
import { thumbAsk } from "../render/thumbs";
import type { AmountSpec, ChoiceSpec, FlagSpec } from "../settings/spec";
import { ColourButton } from "../palette/ColourPicker";
import { heldByMerge, newGestureId, useApp } from "../state/store";
import { useUi } from "../actions";
import { ColourAlphaChart } from "./ColourAlphaChart";
import { SurrogateCard } from "./SurrogateCard";
import { pins, usePins } from "./effectList";
import { paramDefault, paramShown, paramValue, settingFor } from "./catalogue";
import { EffectIcon, Icon, isIconName, type IconName } from "./icons";

const STEP_PX = 70; // a step tile and the arrow after it
const MIN_PER_ROW = 3;
const PIC = 160; // the long side of the layer's picture every tile here is drawn from

/** How many switched-on steps a picture after step `index` shows (-1: the plain layer). */
export function upToStep(layer: Pick<Layer, "effects">, index: number): number {
  return layer.effects.slice(0, index + 1).filter((e) => e.enabled).length;
}

/** A picker tile's look: the layer with this effect after its steps, at the effect's preview
 *  settings (strong enough to show at a tile's size; + Effect adds it at its defaults). */
export function pickerLook(layer: Layer, spec: Pick<EffectSpec, "kind" | "preview">): Look {
  return { ...layer, effects_on: true, effects: [...stackFor(layer), { id: "picker", kind: spec.kind, enabled: true, params: structuredClone(spec.preview ?? {}) }] };
}

/** Whether an effect works on the shape's edge, so its tile needs a layer with one: the Shape effects and Choke / spread. */
export function cutsOut(spec: Pick<EffectSpec, "kind" | "group">): boolean {
  return spec.group === "Shape" || spec.kind === "choke";
}

const cutouts = new WeakMap<RawPicture, RawPicture>();

/** The picture a picker tile starts from: for an effect that works on the shape's edge, an opaque
 *  layer cut to a sample disc (so there is an edge to act on); otherwise the layer's own picture. */
export function pickerPicture(raw: RawPicture | null, spec: Pick<EffectSpec, "kind" | "group">): RawPicture | null {
  if (!raw || !cutsOut(spec)) return raw;
  const { pixels, width, height } = raw;
  for (let i = 3; i < pixels.length; i += 4) if (pixels[i] < 250) return raw; // it has a shape of its own
  const done = cutouts.get(raw);
  if (done) return done;
  const out = new Uint8ClampedArray(pixels);
  const r = 0.36 * Math.min(width, height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const d = Math.hypot(x + 0.5 - width / 2, y + 0.5 - height / 2);
      out[(y * width + x) * 4 + 3] = Math.round(255 * Math.min(1, Math.max(0, r - d + 0.5)));
    }
  const cut = { ...raw, pixels: out };
  cutouts.set(raw, cut);
  return cut;
}

type Rect = { x0: number; y0: number; x1: number; y1: number };

/** A layer-space point as a place on the centre pad, (0, 0) top left to (1, 1) bottom right of the canvas `rect`. */
export function pointToPad(p: number[], t: Transform, rect: Rect): [number, number] {
  const [x, y] = apply(placeAffine(t), p[0], p[1]);
  return [(x - rect.x0) / (rect.x1 - rect.x0), (y - rect.y0) / (rect.y1 - rect.y0)];
}

/** A place on the centre pad as the layer-space point under it, to three places. */
export function padToPoint([u, v]: number[], t: Transform, rect: Rect): number[] {
  const x = rect.x0 + u * (rect.x1 - rect.x0);
  const y = rect.y0 + v * (rect.y1 - rect.y0);
  return apply(localAffine(t), x, y).map((n) => +n.toFixed(3) || 0);
}

/** Enter or Space on a step tile picks it; keys pressed on the tile's own buttons are theirs. */
export function stepKeyDown(e: { key: string; target: unknown; currentTarget: unknown; preventDefault: () => void }, onPick: () => void): void {
  if (e.target !== e.currentTarget || (e.key !== "Enter" && e.key !== " ")) return;
  if (e.key === " ") e.preventDefault(); // not a page scroll
  onPick();
}

/** The icon on a setting's row: the spec's own when it names one, else what kind of setting it is. */
export function paramIcon(p: Pick<EffectParam, "name" | "kind" | "unit" | "icon">): IconName {
  if (isIconName(p.icon)) return p.icon;
  if (p.kind === "point" || p.unit === "point" || /centre|center|point/.test(p.name)) return "centre";
  if (p.unit === "angle" || p.unit === "turn" || /angle/.test(p.name)) return "angle";
  if (p.kind === "colour") return "swatch";
  if (p.kind === "choice") return "choice";
  if (p.kind === "flag") return "flag";
  if (/scale|zoom/.test(p.name)) return "scale";
  if (/soft|smooth|falloff/.test(p.name)) return "soft";
  if (/levels|black|white|midtones/.test(p.name)) return "levels";
  if (p.unit === "size" || /radius|size|width/.test(p.name)) return "radius";
  return "amount";
}

/** The layer's own picture, of the whole canvas, as the engine draws it: every tile here is drawn from it. */
export function useLayerPicture(layer: Layer | null, view = "effects"): RawPicture | null {
  const [raw, setRaw] = useState<RawPicture | null>(null);
  const key = useApp((s) => (layer ? s.renderKeys[layer.id] : undefined));
  const busy = useApp((s) => s.gestures > 0);
  const doc = useApp((s) => s.doc);
  const aspect = doc ? doc.canvas.width_px / doc.canvas.height_px : 1;
  const width = aspect >= 1 ? PIC : Math.max(8, Math.round(PIC * aspect));
  const height = aspect >= 1 ? Math.max(8, Math.round(PIC / aspect)) : PIC;
  useEffect(() => {
    if (!doc || !layer || !key || busy) return;
    const ask = thumbAsk(layer.id, view);
    const off = onFrame("thumb", (frame) => ask.takes(frame.header) && setRaw(rawPicture(frame)));
    const timer = window.setTimeout(() => sendMessage({ type: "render", layer: layer.id, kind: "thumb", region: pictureRegion(doc, width, height), req: ask.req, slot: ask.slot }), 300);
    return () => {
      window.clearTimeout(timer);
      off();
    };
  }, [layer?.id, key, busy, width, height]); // eslint-disable-line react-hooks/exhaustive-deps
  return raw;
}

/** A picture of the layer as the canvas shows it, through its first `upTo` switched-on steps. */
export function Pic({ raw, look, upTo }: { raw: RawPicture | null; look: Look; upTo?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const catalogue = useApp((s) => s.effectCatalogue);
  // only what this picture shows: an edit to a later step leaves it alone
  const key = lookKey(look, upTo, !!raw?.transform);
  useEffect(() => drawOwnLook(ref.current, raw, look, upTo), [raw, key, catalogue]); // eslint-disable-line react-hooks/exhaustive-deps
  return <canvas ref={ref} className="fx-pic" width={raw?.width ?? 1} height={raw?.height ?? 1} />;
}

/** The chain's cells (indices 0..n-1) in rows of `perRow`, read left to right. */
export function chainRows(n: number, perRow: number): number[][] {
  const rows: number[][] = [];
  for (let i = 0; i < n; i += perRow) rows.push(Array.from({ length: Math.min(perRow, n - i) }, (_, k) => i + k));
  return rows;
}

/** The tab's name: "Effects", with the size of the stack when there is one. */
export function tabLabel(layer: Layer): string {
  return layer.effects.length ? `Effects ${layer.effects.length}` : "Effects";
}

/** A copy of one effect, with its settings, placed just after it. */
export function duplicateCommand(layer: Layer, effectId: string): Command {
  const at = layer.effects.findIndex((e) => e.id === effectId);
  const effect = layer.effects[at];
  return { op: "add_effect", id: layer.id, kind: effect.kind, at: at + 1, params: structuredClone(effect.params) };
}

/** The command that takes one step out of the chain. */
export function removeCommand(layer: Pick<Layer, "id">, effectId: string): Command {
  return { op: "remove_effect", id: layer.id, effect: effectId };
}

/** Whether a press landed outside the picker (false while there is no picker). */
export function isOutside(picker: Node | null, target: EventTarget | null): boolean {
  return !!picker && !picker.contains(target as Node);
}

/** The nearest ancestor that scrolls. */
function scrollParent(el: HTMLElement | null): HTMLElement | null {
  for (let p = el?.parentElement ?? null; p; p = p.parentElement) if (/auto|scroll/.test(getComputedStyle(p).overflowY) && p.scrollHeight > p.clientHeight) return p;
  return null;
}

/** How training treats the effect, when it is not exactly: the mark on its tile, and why. */
export function trainingBadge(spec: EffectSpec): { label: string; help: string } | null {
  if (spec.training === "soft") return { label: "≈ surrogate", help: spec.training_note };
  if (spec.training === "skip") return { label: "not trained", help: spec.training_note };
  return null;
}

/** Where a step dragged from `from` ends up when dropped in `slot` (0 = before the first step,
 *  n = after the last); null when that leaves it where it was. */
export function dropTo(from: number, slot: number): number | null {
  const to = slot > from ? slot - 1 : slot;
  return to === from ? null : to;
}

/** The dumbbell mark of an effect training does not see exactly. `full` adds its words. Hovering it
 *  opens the ≈ card: the curve you see, the smooth one training uses, and why. */
export function TrainingMark({ spec, full, params }: { spec: EffectSpec; full?: boolean; params?: Record<string, unknown> }) {
  const [at, setAt] = useState<DOMRect | null>(null);
  const badge = trainingBadge(spec);
  if (!badge) return null;
  const soft = spec.training === "soft";
  return (
    <span
      className="fx-train-mark"
      data-soft={soft || undefined}
      onPointerEnter={(e) => setAt(e.currentTarget.getBoundingClientRect())}
      onPointerLeave={() => setAt(null)}
      {...helpAttrs(badge.label, badge.help || (soft ? "Training sees a smooth stand-in for this effect." : "Training does not see this effect."))}
    >
      <Icon name={soft ? "train" : "untrained"} size={12} />
      {full ? badge.label : soft ? "≈" : null}
      {at && <SurrogateCard spec={spec} params={params ?? defaultParams(spec)} at={at} />}
    </span>
  );
}

function defaultParams(spec: EffectSpec): Record<string, unknown> {
  return Object.fromEntries(spec.params.map((p) => [p.name, p.default]));
}

/** An effect's marks in a corner of its picture: how training treats it, and (on picker tiles) whether it has an Example. */
function Marks({ spec, example, params }: { spec: EffectSpec; example?: boolean; params?: Record<string, unknown> }) {
  const flask = example && spec.example;
  if (!trainingBadge(spec) && !flask) return null;
  return (
    <span className="fx-marks">
      <TrainingMark spec={spec} params={params} />
      {flask && (
        <span className="fx-example-mark" {...helpAttrs("Example", "This effect has an Example in its settings: a small scene that shows what it is for.")}>
          <Icon name="flask" size={12} />
        </span>
      )}
    </span>
  );
}

export function EffectsTab({ layer }: { layer: Layer }) {
  const catalogue = useApp((s) => s.effectCatalogue);
  const chosen = useApp((s) => s.selectedEffect[layer.id]);
  const [picking, setPicking] = useState(false);
  const windowOpen = useUi((s) => s.dialog === "effects");
  useEffect(() => {
    if (windowOpen) setPicking(false); // the window takes over from the picker
  }, [windowOpen]);
  const effects = layer.effects;
  const found = effects.findIndex((e) => e.id === chosen);
  const sel = found >= 0 ? found : effects.length - 1;
  const effect = effects[sel];
  const spec = effect ? catalogue[effect.kind] : undefined;
  const raw = useLayerPicture(layer);

  return (
    <div className="fx-tab">
      <div className="fx-head">
        <AllEffectsSwitch layer={layer} />
        {layer.kind === "cppn" && <ThroughSwitch layer={layer} />}
        <ApplyButton layer={layer} />
        <button type="button" className="button button-primary fx-add" aria-expanded={picking} onClick={() => setPicking(!picking)} {...helpAttrs("+ Effect", "Adds an effect after the last step.")}>
          <Icon name="plus" />
          Effect
        </button>
        <button type="button" className="button fx-all" aria-label="All effects" onClick={() => useUi.getState().open("effects")} {...helpAttrs("All effects", "Every effect in a window, with search. Pin effects there to choose what + Effect shows.", "Click or `Tab` opens it")}>
          <Icon name="all" />
        </button>
      </div>
      {picking && <Picker layer={layer} raw={raw} onClose={() => setPicking(false)} />}
      <div className="fx-chain-wrap" data-off={(!layer.effects_on && effects.length > 0) || undefined}>
        <Chain layer={layer} raw={raw} sel={sel} onAdd={() => setPicking(true)} />
      </div>
      {effect && spec && <EffectSettings layer={layer} raw={raw} effect={effect} index={sel} spec={spec} />}
      {effect && !spec && <p className="caption">This copy of CPPN Studio does not know the effect “{effect.kind}”; it is kept but not drawn.</p>}
    </div>
  );
}

/** Bake the switched-on steps into pixels; the picture stays the same. */
function ApplyButton({ layer }: { layer: Layer }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const active = layer.effects_on && layer.effects.some((e) => e.enabled);
  return (
    <button
      type="button"
      className="button fx-apply"
      disabled={!active}
      onClick={() => sendCmd({ op: "apply_effects", id: layer.id })}
      {...helpAttrs("Apply", active ? "Bakes the effects into the layer's pixels, like Rasterize. It looks the same, but the effects are gone and the layer becomes a pixel layer." : "There are no switched-on effects to apply.")}
    >
      <Icon name="apply" />
      Apply
    </button>
  );
}

function ThroughSwitch({ layer }: { layer: Extract<Layer, { kind: "cppn" }> }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const on = (layer.train ?? DEFAULT_TRAIN).through_effects;
  const set = (through_effects: boolean) => sendCmd({ op: "set_train", id: layer.id, props: { through_effects } });
  return (
    <button
      type="button"
      className="fx-through"
      aria-pressed={on}
      onClick={() => set(!on)}
      onContextMenu={(e) => {
        e.preventDefault();
        if (on !== DEFAULT_TRAIN.through_effects) set(DEFAULT_TRAIN.through_effects);
      }}
      {...helpAttrs("Train through", on ? "Training compares the layer after its effects with the goals." : "Training compares the layer without its effects with the goals.", "Click switches it · Right-click resets")}
    >
      <Icon name="through" />
      Train through
    </button>
  );
}

/** + Effect: the way to all effects first, then the pinned effects, grouped, each tile a picture of this layer with that effect added. */
function Picker({ layer, raw, onClose }: { layer: Layer; raw: RawPicture | null; onClose: () => void }) {
  const catalogue = useApp((s) => s.effectCatalogue);
  const sendCmd = useApp((s) => s.sendCmd);
  const pinned = usePins(catalogue);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    // A press outside closes the picker and nothing else: the click that follows is swallowed,
    // so what is underneath (even the + Effect button) is not triggered, and the panel keeps its scroll.
    const onDown = (e: PointerEvent) => {
      if (!isOutside(box.current, e.target)) return;
      e.preventDefault(); // no focus move, so no scroll-into-view
      const swallow = (c: MouseEvent) => {
        c.stopPropagation();
        c.preventDefault();
      };
      window.addEventListener("click", swallow, { capture: true, once: true });
      window.setTimeout(() => window.removeEventListener("click", swallow, true), 400);
      const scroller = scrollParent(box.current);
      const top = scroller?.scrollTop;
      onClose();
      if (scroller && top !== undefined) requestAnimationFrame(() => (scroller.scrollTop = top));
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onDown, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onDown, true);
    };
  }, [onClose]);
  const groups = new Map<string, EffectSpec[]>();
  for (const spec of Object.values(catalogue)) if (pinned.has(spec.kind)) groups.set(spec.group, [...(groups.get(spec.group) ?? []), spec]);
  return (
    <div ref={box} className="fx-picker" role="menu" aria-label="Effects">
      <button
        type="button"
        className="fx-all-row"
        onClick={() => {
          onClose();
          useUi.getState().open("effects");
        }}
        {...helpAttrs("All effects", "Every effect in a window, with search. Pin effects there to choose what + Effect shows.", "Click or `Tab` opens it")}
      >
        <Icon name="all" />
        All effects…
        <span className="fx-all-n">{Object.keys(catalogue).length}</span>
        <kbd>Tab</kbd>
      </button>
      {[...groups].map(([group, specs]) => (
        <div key={group} className="fx-picker-group">
          <div className="kit-label">{group}</div>
          <div className="fx-picker-tiles">
            {specs.map((spec) => (
              <button
                key={spec.kind}
                type="button"
                role="menuitem"
                className="fx-picker-tile"
                onClick={() => {
                  sendCmd({ op: "add_effect", id: layer.id, kind: spec.kind });
                  onClose();
                }}
                onContextMenu={(e) => {
                  e.preventDefault();
                  pins.toggle(spec.kind);
                }}
                {...helpAttrs(spec.label, spec.help, "Click adds it after the last step · Right-click unpins")}
              >
                <span className="fx-thumb">
                  <Pic raw={pickerPicture(raw, spec)} look={pickerLook(layer, spec)} />
                  <Marks spec={spec} example />
                </span>
                <span className="fx-picker-name">
                  <EffectIcon svg={spec.icon} />
                  <span className="fx-name-text">{spec.label}</span>
                </span>
              </button>
            ))}
          </div>
        </div>
      ))}
      {!Object.keys(catalogue).length && <p className="caption">The engine has not sent its effects yet.</p>}
      {Object.keys(catalogue).length > 0 && !groups.size && <p className="caption">Nothing is pinned. Pin effects in All effects to show them here.</p>}
      {[...groups.values()].flat().some((spec) => spec.example) && (
        <p className="caption fx-picker-legend">
          <Icon name="flask" size={12} />
          has an example
        </p>
      )}
    </div>
  );
}

/** Turns all of the layer's effects off and on, each step keeping its own eye: the fx mark of the Layers list, where the steps are. */
export function AllEffectsSwitch({ layer }: { layer: Layer }) {
  const sendCmd = useApp((s) => s.sendCmd);
  if (!layer.effects.length) return null;
  return (
    <button type="button" className="fx-through" aria-pressed={layer.effects_on} {...fxMarkerProps(layer, sendCmd)}>
      <Icon name={layer.effects_on ? "eye" : "eyeoff"} />
      {layer.effects_on ? "Effects on" : "Effects off"}
    </button>
  );
}

type Drag = { from: number; slot: number | null };

function Chain({ layer, raw, sel, onAdd }: { layer: Layer; raw: RawPicture | null; sel: number; onAdd: () => void }) {
  const catalogue = useApp((s) => s.effectCatalogue);
  const sendCmd = useApp((s) => s.sendCmd);
  const selectEffect = useApp((s) => s.selectEffect);
  const [ref, width] = useWidth<HTMLDivElement>(376);
  const selected = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const effects = layer.effects;
  const n = effects.length;
  // measured outside the strip, so its scroll bar does not take a step off each row
  const perRow = Math.max(MIN_PER_ROW, Math.floor(width / STEP_PX));
  const cells = n + 2; // the plain layer, each step, the + tile
  const selId = effects[sel]?.id;
  useEffect(() => {
    selected.current?.scrollIntoView({ block: "nearest" }); // newer browsers return a promise: not a cleanup
  }, [selId, n, perRow]);

  // the slot a drop over cell `c` lands in: before the step under the pointer, or after it past its middle
  const over = (c: number) => (e: React.DragEvent) => {
    if (!drag) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
    const box = e.currentTarget.getBoundingClientRect();
    const slot = c === 0 ? 0 : c === cells - 1 ? n : e.clientX < box.left + box.width / 2 ? c - 1 : c;
    if (slot !== drag.slot) setDrag({ ...drag, slot });
  };
  const drop = (e: React.DragEvent) => {
    if (!drag) return;
    e.preventDefault();
    const to = drag.slot === null ? null : dropTo(drag.from, drag.slot);
    if (to !== null) sendCmd({ op: "move_effect", id: layer.id, effect: effects[drag.from].id, to });
    setDrag(null);
  };

  const cell = (c: number): ReactNode => {
    const i = c - 1; // the step's index in the stack
    const next = effects[c]; // the step this cell's arrow leads into
    const classes = ["fx-cell", c % perRow === perRow - 1 && "endrow", c >= cells - 2 && "last", next && !next.enabled && "dashed"].filter(Boolean).join(" ");
    const bar = drag?.slot !== null && drag?.slot !== undefined && dropTo(drag.from, drag.slot) !== null && (drag.slot === i || (c === cells - 1 && drag.slot === n));
    return (
      <div key={c} className={classes} onDragOver={over(c)} onDrop={drop}>
        {c > 0 && c % perRow === 0 && (
          <span className="fx-turn" aria-hidden="true">
            <Icon name="turn" size={12} />
          </span>
        )}
        {bar && <span className="fx-drop" />}
        {c === 0 ? (
          <div className="fx-step src" {...helpAttrs("Layer", "The layer as it is before any effect: step 1 starts from this.")}>
            <Pic raw={raw} look={layer} upTo={0} />
            <span className="fx-name">
              <Icon name="layerSrc" />
              <span className="fx-name-text">Layer</span>
            </span>
            <span className="fx-eye" />
          </div>
        ) : c === cells - 1 ? (
          <button type="button" className="fx-step add" onClick={onAdd} {...helpAttrs("+ Effect", "Adds an effect after the last step.")}>
            <span className="fx-add-pic">
              <Icon name="plus" />
            </span>
            <span className="fx-name">Effect</span>
          </button>
        ) : (
          <Step layer={layer} raw={raw} index={i} spec={catalogue[effects[i].kind]} selected={i === sel} result={i === n - 1} ghost={drag?.from === i} stepRef={i === sel ? selected : undefined} onPick={() => selectEffect(layer.id, effects[i].id)} onDragStart={() => setDrag({ from: i, slot: null })} onDragEnd={() => setDrag(null)} />
        )}
      </div>
    );
  };

  return (
    <div ref={ref} className="fx-chain-box">
      <div className="kit-label fx-label" {...helpAttrs("Order applied", "Steps apply in number order, left to right and row by row; the last is the result.")}>
        <Icon name="fx" size={12} />
        Order applied
        <span>
          {effects.filter((e) => e.enabled).length} of {n} on
        </span>
      </div>
      <div className="fx-chain" style={{ "--fx-cols": perRow } as React.CSSProperties} data-scrolls={chainRows(cells, perRow).length > 3 || undefined}>
        {chainRows(cells, perRow).map((row) => (
          <div key={row[0]} className="fx-row">
            {row.map(cell)}
          </div>
        ))}
      </div>
    </div>
  );
}

type StepProps = {
  layer: Layer;
  raw: RawPicture | null;
  index: number;
  spec: EffectSpec | undefined;
  selected: boolean;
  result: boolean;
  ghost: boolean;
  stepRef?: React.Ref<HTMLDivElement>;
  onPick: () => void;
  onDragStart: () => void;
  onDragEnd: () => void;
};

function Step({ layer, raw, index, spec, selected, result, ghost, stepRef, onPick, onDragStart, onDragEnd }: StepProps) {
  const sendCmd = useApp((s) => s.sendCmd);
  const effect = layer.effects[index];
  const label = spec?.label ?? effect.kind;
  return (
    <div
      ref={stepRef}
      className="fx-step"
      role="button"
      tabIndex={0}
      aria-label={`Step ${index + 1}: ${label}`}
      aria-pressed={selected}
      data-sel={selected || undefined}
      data-off={!effect.enabled || undefined}
      data-result={result || undefined}
      data-ghost={ghost || undefined}
      draggable
      onClick={onPick}
      onContextMenu={(e) => {
        e.preventDefault();
        e.stopPropagation();
        sendCmd(removeCommand(layer, effect.id));
      }}
      onKeyDown={(e) => stepKeyDown(e, onPick)}
      onDragStart={(e) => {
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", effect.id);
        onDragStart();
      }}
      onDragEnd={onDragEnd}
      {...helpAttrs(label, `Step ${index + 1}. ${spec?.help ?? ""}`.trim(), "Click selects · Right-click removes · Drag reorders")}
    >
      <span className="fx-no">{index + 1}</span>
      <span className="fx-thumb">
        <Pic raw={raw} look={layer} upTo={upToStep(layer, index)} />
        {spec && <Marks spec={spec} params={{ ...defaultParams(spec), ...effect.params }} />}
      </span>
      <span className="fx-name">
        {spec && <EffectIcon svg={spec.icon} />}
        <span className="fx-name-text">{label}</span>
      </span>
      <button
        type="button"
        className="fx-eye"
        aria-label={effect.enabled ? "Switch off" : "Switch on"}
        aria-pressed={effect.enabled}
        onClick={(e) => {
          e.stopPropagation();
          sendCmd({ op: "set_effect", id: layer.id, effect: effect.id, props: { enabled: !effect.enabled } });
        }}
        {...helpAttrs(effect.enabled ? "Shown" : "Switched off", effect.enabled ? "Click switches this step off; it keeps its place." : "Click switches this step back on.")}
      >
        <Icon name={effect.enabled ? "eye" : "eyeoff"} />
      </button>
      <span className="fx-hov">
        <button
          type="button"
          aria-label="Duplicate"
          onClick={(e) => {
            e.stopPropagation();
            sendCmd(duplicateCommand(layer, effect.id));
          }}
          {...helpAttrs("Duplicate", "Adds a copy of this step, with its settings, just after it.")}
        >
          <Icon name="dup" size={12} />
        </button>
        <button
          type="button"
          aria-label="Remove"
          className="del"
          onClick={(e) => {
            e.stopPropagation();
            sendCmd(removeCommand(layer, effect.id));
          }}
          {...helpAttrs("Remove", "Takes this step out of the chain.")}
        >
          <Icon name="del" size={12} />
        </button>
      </span>
    </div>
  );
}

/** One drag of a slider inside is one gesture: the canvas asks the engine for nothing until it ends. */
function Held({ children }: { children: ReactNode }) {
  return (
    <div
      className="fx-held"
      onPointerDownCapture={(e) => {
        if (e.button !== 0) return;
        const state = useApp.getState();
        const release = state.holdGesture();
        const end = () => {
          release();
          window.removeEventListener("pointerup", end, true);
          window.removeEventListener("pointercancel", end, true);
        };
        window.addEventListener("pointerup", end, true);
        window.addEventListener("pointercancel", end, true);
      }}
    >
      {children}
    </div>
  );
}

function EffectSettings({ layer, raw, effect, index, spec }: { layer: Layer; raw: RawPicture | null; effect: Effect; index: number; spec: EffectSpec }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const send = useApp((s) => s.send);
  const aspect = useApp((s) => (s.doc ? s.doc.canvas.width_px / s.doc.canvas.height_px : 1));
  const setParam = (name: string, value: Effect["params"][string], gesture?: string) => sendCmd({ op: "set_effect", id: layer.id, effect: effect.id, props: { params: { [name]: value } } }, gesture);
  const value = (p: EffectParam) => paramValue(spec.params, p, effect.params);
  const n = index + 1;
  const paramControl = (p: EffectParam): ReactNode => {
    if (spec.kind === "hue_saturation" && (p.name === "hue" || p.name === "saturation")) {
      // hue and saturation as coloured strips (the Layer settings' specs), tied to the wheel above
      const layerSpec = p.name === "hue" ? LAYER.hue : LAYER.saturation;
      return (
        <Held>
          <Setting spec={layerSpec} link={p.name === "hue" ? "col:h" : "col:s"} value={value(p) as number} onChange={(v, g) => setParam(p.name, v, g)} />
        </Held>
      );
    }
    if (p.kind === "curves") return <CurvesParam raw={raw} layer={layer} upTo={upToStep(layer, index - 1)} curves={value(p) as Curves} onChange={(v, g) => setParam(p.name, v, g)} />;
    const setting = settingFor({ ...p, default: paramDefault(spec.params, p, effect.params) });
    if (setting?.kind === "amount")
      return (
        <Held>
          <Setting spec={setting as AmountSpec} value={value(p) as number} onChange={(v, g) => setParam(p.name, v, g)} />
        </Held>
      );
    if (setting?.kind === "choice") return <Setting spec={setting as ChoiceSpec<string>} value={value(p) as string} onChange={(v) => setParam(p.name, v)} />;
    if (setting?.kind === "flag") return <Setting spec={setting as FlagSpec} value={value(p) as boolean} onChange={(v) => setParam(p.name, v)} />;
    if (p.kind === "colour") return <ColourParam key={`${layer.id}/${effect.id}/${p.name}`} param={p} value={value(p) as string} without={{ layer: layer.id, effect: effect.id }} onChange={(v, g) => setParam(p.name, v, g)} />;
    if (p.kind === "point") return <PointPad param={p} value={value(p) as number[]} raw={raw} layer={layer} upTo={upToStep(layer, index - 1)} onChange={(v, g) => setParam(p.name, v, g)} />;
    return null;
  };
  return (
    <div className="fx-settings">
      <div className="fx-title">
        <span className="fx-no">{n}</span>
        <EffectIcon svg={spec.icon} />
        <span className="fx-title-name" {...helpAttrs(spec.label, spec.help)}>
          {spec.label}
        </span>
        <TrainingMark spec={spec} full params={{ ...defaultParams(spec), ...effect.params }} />
        <span className="grow" />
        {spec.example && (
          <button type="button" className="button" onClick={() => heldByMerge([layer.id]) || send({ type: "place_example", kind: spec.kind, above: layer.id } satisfies PlaceExampleMessage)} {...helpAttrs("Example", "Adds a small example that shows what this effect is for.")}>
            <Icon name="flask" />
            Example
          </button>
        )}
        <span className="fx-ba" style={{ "--fx-aspect": aspect } as React.CSSProperties}>
          <span {...helpAttrs(`Into step ${n}`, "The layer as this step receives it.")}>
            <Pic raw={raw} look={layer} upTo={upToStep(layer, index - 1)} />
          </span>
          <Icon name="arrow" size={10} />
          <span {...helpAttrs(`Out of step ${n}`, "The layer after this step.")}>
            <Pic raw={raw} look={layer} upTo={upToStep(layer, index)} />
          </span>
        </span>
      </div>
      {spec.kind === "hue_saturation" && (
        <div className="kit-wheelrow">
          <Held>
            <HueWheel
              hue={Number(effect.params.hue ?? 0)}
              saturation={Number(effect.params.saturation ?? 0)}
              onChange={(p, g) => sendCmd({ op: "set_effect", id: layer.id, effect: effect.id, props: { params: p } }, g)}
            />
          </Held>
        </div>
      )}
      {spec.kind === "colour_to_alpha" && (
        <ColourAlphaChart
          colour={String(value(spec.params[0]))}
          range={Number(effect.params.range ?? spec.params.find((p) => p.name === "range")?.default ?? 0)}
          falloff={Number(effect.params.falloff ?? spec.params.find((p) => p.name === "falloff")?.default ?? 0)}
          defaults={{ range: Number(spec.params.find((p) => p.name === "range")?.default ?? 0), falloff: Number(spec.params.find((p) => p.name === "falloff")?.default ?? 0) }}
          onChange={(params, g) => sendCmd({ op: "set_effect", id: layer.id, effect: effect.id, props: { params } }, g)}
        />
      )}
      {spec.params.filter((p) => paramShown(spec.params, p, effect.params)).map((p) => {
        const control = paramControl(p);
        return (
          control && (
            <div key={p.name} className="fx-param">
              <Icon name={paramIcon(p)} />
              <div className="fx-param-control">{control}</div>
            </div>
          )
        );
      })}
    </div>
  );
}

const SUFFIX: Record<Channel, string> = { all: "", r: " · R", g: " · G", b: " · B", a: " · A" };

/**
 * A curves setting (Tone curve): a channel, its curve drawn over the histogram of the picture going
 * into this step, its levels, and its exposure and contrast. The whole curves object goes with
 * every change: the engine replaces it as one value.
 */
function CurvesParam({ raw, layer, upTo, curves, onChange }: { raw: RawPicture | null; layer: Layer; upTo: number; curves: Curves; onChange: (v: Curves, gesture?: string) => void }) {
  const [channel, setChannel] = useState<Channel>("all");
  const catalogue = useApp((s) => s.effectCatalogue);
  const into = lookKey(layer, upTo, !!raw?.transform);
  const pixels = useMemo(() => (raw ? ownLook(raw, layer, upTo) : null), [raw, into, catalogue]); // eslint-disable-line react-hooks/exhaustive-deps
  const hist = useMemo(() => (pixels ? histogram(pixels, channel) : undefined), [pixels, channel]);
  const own = curves[channel];
  const setCurve = (ch: CurveChannel, patch: { exposure?: number; contrast?: number; points?: CurvePoint[] | null; levels?: Levels | null }, gesture?: string) => {
    const next = { ...curves };
    const merged: Record<string, unknown> = { ...next[ch], ...patch };
    for (const k of ["points", "levels", "exposure", "contrast"]) if (!merged[k]) delete merged[k];
    if (Object.keys(merged).length) next[ch] = merged;
    else delete next[ch];
    onChange(next, gesture);
  };
  return (
    <div className="fx-curves">
      <Setting spec={LAYER.channel} value={channel} onChange={setChannel} />
      <Held>
        <CurveEditor curves={curves} channel={channel} onPoints={(points, g) => setCurve(channel, { points }, g)} onTone={(patch, g) => setCurve(channel, patch, g)} histogram={hist} />
        <LevelsRow levels={own?.levels} onChange={(levels, g) => setCurve(channel, { levels }, g)} />
        <div className="kit-stack">
          <Setting spec={LAYER.exposure} label={LAYER.exposure.label + SUFFIX[channel]} link="col:e" value={own?.exposure ?? 0} onChange={(v, g) => setCurve(channel, { exposure: v }, g)} />
          <Setting spec={LAYER.contrast} label={LAYER.contrast.label + SUFFIX[channel]} link="col:c" value={own?.contrast ?? 0} onChange={(v, g) => setCurve(channel, { contrast: v }, g)} />
        </div>
      </Held>
    </div>
  );
}

function ColourParam({ param, value, without, onChange }: { param: EffectParam; value: string; without?: { layer: string; effect: string }; onChange: (v: string, gesture: string) => void }) {
  const mine = useRef<((hex: string, done: boolean) => void) | null>(null);
  const picking = useApp((s) => !!s.eyedropper && s.eyedropper.pick === mine.current);
  const setEyedropper = useApp((s) => s.setEyedropper);
  useEffect(() => () => {
    if (mine.current && useApp.getState().eyedropper?.pick === mine.current) useApp.getState().setEyedropper(null);
  }, []);
  const pickOnCanvas = () => {
    if (picking) return setEyedropper(null);
    const g = newGestureId(); // the whole pick, every colour passed over on the way, is one undo step
    const pick = (hex: string, done: boolean) => {
      onChange(hex, g);
      if (done) setEyedropper(null);
    };
    const before = value;
    mine.current = pick;
    setEyedropper({ pick, cancel: () => onChange(before, g), without });
  };
  return (
    <div
      className="fx-colour"
      {...helpAttrs(param.label, param.help, "Right-click resets")}
      onContextMenu={(e) => {
        e.preventDefault();
        if (value !== param.default) onChange(param.default as string, newGestureId());
      }}
    >
      <span>{param.label}</span>
      <span className="fx-colour-pick">
        <button
          type="button"
          className="icon-button"
          data-active={picking || undefined}
          aria-pressed={picking}
          onClick={pickOnCanvas}
          {...helpAttrs("Pick from canvas", "Hold the mouse down on the canvas and move: the colour follows it live, as it was before this effect.", "Release to keep · `Esc` cancels")}
        >
          <Icon name="eyedropper" />
        </button>
        <ColourButton name={param.label} help={param.help} value={value} resetTo={param.default as string} onChange={onChange} />
      </span>
    </div>
  );
}

/**
 * A point in layer coordinates as a dot on a small picture of the canvas (the layer going into this
 * step): drag moves it, live, as one undo step; right-click resets it.
 */
function PointPad({ param, value, raw, layer, upTo, onChange }: { param: EffectParam; value: number[]; raw: RawPicture | null; layer: Layer; upTo: number; onChange: (v: number[], gesture: string) => void }) {
  const doc = useApp((s) => s.doc);
  const gesture = useRef<string | null>(null);
  if (!doc) return null;
  const rect = canvasRect(doc);
  const fallback = param.default as number[];
  const [u, v] = pointToPad(value, layer.transform, rect);
  const inside = u >= 0 && u <= 1 && v >= 0 && v <= 1;
  const clamp = (n: number) => Math.min(1, Math.max(0, n));
  const at = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return padToPoint([clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)], layer.transform, rect);
  };
  return (
    <div className="fx-pad-row">
      <span className="fx-pad-label">{param.label}</span>
      <Held>
        <div
          className="fx-pad"
          style={{ "--fx-aspect": (rect.x1 - rect.x0) / (rect.y1 - rect.y0) } as React.CSSProperties}
          {...helpAttrs(param.label, param.help, "Drag · Right-click resets")}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            gesture.current = newGestureId();
            onChange(at(e), gesture.current);
          }}
          onPointerMove={(e) => gesture.current && onChange(at(e), gesture.current)}
          onPointerUp={() => (gesture.current = null)}
          onPointerCancel={() => (gesture.current = null)}
          onContextMenu={(e) => {
            e.preventDefault();
            if (value[0] !== fallback[0] || value[1] !== fallback[1]) onChange([...fallback], newGestureId());
          }}
        >
          <Pic raw={raw} look={layer} upTo={upTo} />
          <span className="fx-pad-cross" style={{ left: `${clamp(u) * 100}%`, top: `${clamp(v) * 100}%` }} />
          <span className="fx-pad-dot" data-outside={!inside || undefined} style={{ left: `${clamp(u) * 100}%`, top: `${clamp(v) * 100}%` }} />
        </div>
      </Held>
      <span className="fx-pad-value">
        {value[0].toFixed(2)}, {value[1].toFixed(2)}
      </span>
    </div>
  );
}
