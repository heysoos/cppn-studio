// The UI's view of the session. The engine owns the document; edits are applied here first
// (optimistically) and then reconciled with the engine's reply.
import { fanOut, pickLayers, type PickMode } from "../multi";
import type { TargetView } from "../targetView";
import { create } from "zustand";
import type { GradHistogram } from "../kit/gradChart";
import type { Command, CopyAsked, Doc, EffectSpec, HistoryRow, Layer, Preset, ProjectInfo, RecentProject, ServerMessage, StateMessage, TrainEvent, TrainStatus, UndoInfo } from "../protocol";
import { putBack, takeHold, type Held } from "../layers/placing";
import { groupOf, orderOf, unfolded } from "../layers/tree";
import { mayPass, receiveHistory, receivePictures, useHistory } from "../history/steps";
import { applyLocal } from "./applyCmd";
import { viewAfterResize } from "../render/scheduler";
import { brushOnPick } from "../layers/kinds";
import { DEFAULT_BRUSH, type Brush } from "./brush";
import { quickOff, staysQuick, type Quick } from "./quickMode";
import { DEFAULT_FILL, sameSelection, selectionAfterDoc, type FillSettings, type Selection, type SelectionOp, type SelectionShape } from "./selection";

/** The properties panel's tabs: all four for a CPPN layer, Layer and Effects for the others. */
export type PanelTab = "network" | "train" | "layer" | "effects";

export type Tool = "move" | "hand" | "brush" | "eraser" | "marquee" | "fill" | "eyedropper" | "text";
export type { Brush };
/** The brush and the eraser: the tools that paint. */
export const paints = (tool: Tool): tool is "brush" | "eraser" => tool === "brush" || tool === "eraser";
/** The tools that change a layer's pixels or its mask: the brush, the eraser and fill. */
export const marks = (tool: Tool): boolean => paints(tool) || tool === "fill";
export type Viewport = { cx: number; cy: number; zoom: number };
export type ExportState = { stage: "image" | "layers"; done: number; total: number } | null;
export type EngineStatus = { device: string; gpuName: string; vramUsed: number; vramTotal: number; lastRenderMs: number; version: string };

export const SETTLE_MS = 120;

type Sender = (message: object) => void;
let sender: Sender = () => {};
/** The socket registers itself here; tests register a spy. */
export function setSender(fn: Sender): void {
  sender = fn;
}

export type AppState = {
  connected: boolean;
  doc: Doc | null;
  renderKeys: Record<string, string>;
  maskKeys: Record<string, string | null>;
  anchors: Record<string, number>;
  /** Layers whose training can be carried on, with the step it left off at. */
  trainStates: Record<string, number>;
  /** Whether the canvas shows the picture, the target layers, or one over the other. */
  targetView: TargetView;
  setTargetView: (view: TargetView) => void;
  undo: UndoInfo;
  project: ProjectInfo;
  recovery: { name: string; savedAt: string } | null;
  presets: Preset[];
  blendModes: string[];
  training: TrainStatus | null;
  trainHistory: HistoryRow[];
  trainEvents: TrainEvent[]; // settings changed during the current run
  /** Each layer's last gradient histogram from a run, kept after it stops; by layer id. */
  gradHists: Record<string, GradHistogram>;
  forgetGradHist: (layerId: string) => void;
  trainCaps: { style: boolean; text: boolean };
  effectCatalogue: Record<string, EffectSpec>;
  /** File > Open recent, newest first. */
  recent: RecentProject[];
  /** Values Randomise must leave alone, keyed "<layer id>/<setting>". Not part of the document. */
  locks: Record<string, true>;
  toggleLock: (key: string) => void;
  /** Unlock everything of one layer. */
  clearLocks: (layerId: string) => void;

  selectedId: string | null;
  /** Every selected layer; `selectedId`, the main one that the panels show, is the last. */
  selectedIds: string[];
  viewport: Viewport;
  viewSize: { width: number; height: number };
  needsFit: boolean;
  tool: Tool;
  /** Transform mode (Ctrl+T): a box around the selected layer to move, scale and turn it by. */
  transforming: boolean;
  /** Turning transform mode off keeps the changes (Enter); `cancelTransform` (Esc) undoes them. */
  setTransforming: (on: boolean) => void;
  /** While transforming: the one gesture every change goes under, where each layer started, and the
   *  tool to give back after (a brush, fill, marquee or text tool is set aside for the box). */
  transformEdit: { gesture: string; held: Held; tool?: Tool } | null;
  cancelTransform: () => void;
  theme: string;
  status: EngineStatus | null;
  message: { text: string; kind: "error" | "info" } | null;
  exporting: ExportState;

  lastSeq: number;
  /** The last merge sent: its command, and the layers it takes away. */
  merging: { seq: number; ids: string[] } | null;
  /** A layer the engine made whose reply came behind newer edits: selected when they land. */
  madeLate: { id: string; picks: number } | null;
  /** How many times the user has chosen what is selected (a press that begins a drag counts). */
  picks: number;
  keepSelection: () => void;
  /** The newest edit the engine has answered. */
  lastAck: number;
  gestures: number;
  settleAt: number;

  receive: (msg: ServerMessage) => void;
  sendCmd: (cmd: Command, gesture?: string) => void;
  send: (message: object) => void;
  select: (id: string | null, mode?: PickMode) => void;
  /** Make one of the selected layers the main one. */
  setMain: (id: string) => void;
  setViewport: (v: Viewport) => void;
  setViewSize: (width: number, height: number) => void;
  requestFit: () => void;
  setTool: (tool: Tool) => void;
  brush: Brush;
  setBrush: (patch: Partial<Brush>) => void;
  /** The marquee's selection, in document coordinates: painting, filling and clearing stay inside it. */
  selection: Selection | null;
  /** Change the selection, as an undo step named `label` (one step for all of a `gesture`). */
  setSelection: (selection: Selection | null, label?: string, gesture?: string) => void;
  marqueeShape: SelectionShape;
  setMarqueeShape: (shape: SelectionShape) => void;
  /** What a marquee drag does to the selection there is; Shift and Alt pick add or subtract for one drag. */
  marqueeOp: SelectionOp;
  setMarqueeOp: (op: SelectionOp) => void;
  /** While on, the brush, the eraser and fill change the selection, shown as a mask (see quick.ts). */
  quick: Quick | null;
  /** The last edit sent whose selection only the engine can work out: until it is answered, `selection` is the one before. */
  selecting: number;
  /** Undos, redos and jumps in the history: how many were asked for, and how many the document here has had. */
  stepsAsked: number;
  stepsDone: number;
  /** The last one asked for that may change the selection, and the last edit sent that does. */
  stepSelecting: number;
  selectionSent: number;
  /** The same for undos that may change which layers there are, and the last command that did. */
  stepRegrouping: number;
  layersSent: number;
  /** Ask for an undo, a redo or a jump. */
  goStep: (message: { type: "undo" } | { type: "redo" } | { type: "jump"; step: number }) => void;
  /** The selection last dropped, for Reselect. */
  lastSelection: Selection | null;
  /** The selection the last copy of pixels came from: a paste lands them there and selects them. */
  copiedFrom: Selection | null;
  /** While set, a press on the canvas picks the colour under it, live as the pointer moves. */
  eyedropper: Eyedropper | null;
  setEyedropper: (eyedropper: Eyedropper | null) => void;
  fill: FillSettings;
  setFill: (patch: Partial<FillSettings>) => void;
  /** The layer whose mask is shown on the canvas in place of the picture, if any. */
  maskView: string | null;
  /** The tab the properties panel shows for a CPPN layer. */
  panelTab: PanelTab;
  setPanelTab: (tab: PanelTab) => void;
  /** The weights drawer under the canvas is open (for the selected CPPN layer). */
  weightsOpen: boolean;
  setWeightsOpen: (open: boolean) => void;
  /** What the weights drawer shows: the weights, their change, or the gradients. */
  weightsMode: "w" | "d" | "g";
  setWeightsMode: (mode: "w" | "d" | "g") => void;
  /** The effect whose settings the Effects tab shows, per layer. */
  selectedEffect: Record<string, string>;
  selectEffect: (layerId: string, effectId: string) => void;
  /** Select the layer that is training, alone, and show its Train tab. Nothing while none trains. */
  showTraining: () => void;
  setMaskView: (layerId: string | null) => void;
  /** The layers shown on the canvas by themselves, if any (see solo.ts). */
  solo: string[];
  setSolo: (layerIds: string[]) => void;
  /** While brushing a mask: show the whole layer with the hidden parts tinted red, rather than the result. */
  maskOverlay: boolean;
  setMaskOverlay: (on: boolean) => void;
  setTheme: (theme: string) => void;
  setStatus: (status: EngineStatus) => void;
  setConnected: (connected: boolean) => void;
  notify: (text: string, kind?: "error" | "info") => void;
  clearMessage: () => void;
  beginExport: () => void;
  /** A drag or slider hold starts: the engine is asked for no pictures until it ends. Returns its
   * end, which counts once however often it is called, so a drag dropped part-way cannot leave one held. */
  holdGesture: () => () => void;
};

/** `pick` gets each colour as "#rrggbb", with `done` on release; `without` leaves out the effect being set, so it does not pick its own result. */
/** A colour picked off the canvas: `pick` on every move and on release; `cancel` (Esc mid-drag) puts back what was there. */
export type Eyedropper = { pick: (hex: string, done: boolean) => void; cancel?: () => void; without?: { layer: string; effect: string } };

const EMPTY_UNDO: UndoInfo = { canUndo: false, canRedo: false, undoLabel: null, redoLabel: null };

/** Each copy the page has made and named, and the layer it is a copy of. */
const copies = new Map<string, string>();
/** Those of them that were asked for by themselves, not as members of a copied group. */
const named = new Set<string>();
export const copySource = (id: string): string | undefined => copies.get(id);

/** What the page knows of copies before the engine answers: their sources' pictures are their own, a
 * solo shows them too, and they are selected, the main layer's copy last. */
function withCopies(state: AppState, wanted: CopyAsked[]): Partial<AppState> {
  const made = wanted.filter((w): w is CopyAsked & { copy: string } => !!w.copy).sort((a, b) => Number(a.id === state.selectedId) - Number(b.id === state.selectedId));
  if (!made.length) return {};
  const all = made.flatMap((w) => [[w.id, w.copy], ...Object.entries(w.members ?? {})]); // what a copied group holds is copied too
  for (const [id, copy] of all) copies.set(copy, id);
  for (const { copy } of made) named.add(copy);
  const keys = <T>(of: Record<string, T>) => ({ ...of, ...Object.fromEntries(all.filter(([id]) => id in of).map(([id, copy]) => [copy, of[id]])) });
  const selectedIds = made.map((m) => m.copy);
  return {
    renderKeys: keys(state.renderKeys),
    maskKeys: keys(state.maskKeys),
    ...(state.solo.length ? { solo: [...state.solo, ...selectedIds] } : {}),
    ...chosen(state, selectedIds),
  };
}

/** Whether an edit or an undo on its way brings a selection only the engine knows. (An undo that passes no change of the selection does not: what is done after it starts at once.) */
export const selectionComing = (state: AppState): boolean => state.lastAck < state.selecting || state.stepsDone < state.stepSelecting;

/** Whether an undo on its way may change which layers there are, their order or groups: what is done next waits for it
 *  (see input/gate.ts), or it would be done to the layers from before. */
export const layersComing = (state: AppState): boolean => state.stepsDone < state.stepRegrouping;

/** The commands that change which layers there are, their order or their groups. */
const REGROUPING = /^(add_(cppn|image|pixels|text)|remove_layer|duplicate_layers?|paste_layers|merge_\w+|stamp_visible|move_layers?|group|ungroup)$/;

/** The selection as the user makes it: a layer the engine makes for an earlier edit no longer takes it. */
export function chosen(state: AppState, selectedIds: string[]): Pick<AppState, "selectedIds" | "selectedId" | "picks"> {
  return { selectedIds, selectedId: selectedIds[selectedIds.length - 1] ?? null, picks: state.picks + 1 };
}

/** `picks` when each edit not answered yet was sent. */
const sentAt = new Map<number, number>();
/** `picks` when a redo was last asked for. */
let redoAt = -1;
/** The step a jump in the history goes to, when a duplication is redone on the way there. */
let redoTo: number | null = null;
export function noteRedo(pastCopiesTo: number | null = null): void {
  redoAt = useApp.getState().picks;
  redoTo = pastCopiesTo;
}

/** Whether an undo step is a duplication. */
export const isCopying = (label: string | null | undefined): boolean => /^Duplicate (layer|group)/.test(label ?? "");

/** The copies a redo has just made again: they join a solo and are selected, as when they were first made. */
function copiesAgain(state: AppState, msg: StateMessage): string[] {
  if (!isCopying(msg.undo.undoLabel) && (redoTo === null || msg.history?.at !== redoTo)) return [];
  const had = new Set(state.doc?.layers.map((l) => l.id));
  const back = new Set(msg.doc.layers.map((l) => l.id).filter((id) => !had.has(id)));
  return [...named].filter((id) => back.has(id));
}

/** Each merge the engine has answered, oldest first: the result, the layers that went into it, and what was
 * selected and soloed before. */
let merges: { result: string; gone: string[]; selected: string[]; solo: string[] }[] = [];

/** Layer ids across the merges that came or went between two documents: a merge undone gives its result's
 * place to what was there before it, one done (again) gives the place of what went into it to the result. */
function acrossMerges(ids: string[], before: Set<string>, now: Set<string>, was: "selected" | "solo"): string[] {
  let out = ids;
  for (const m of [...merges].reverse()) if (m.gone.every((id) => now.has(id) && !before.has(id))) out = out.flatMap((id) => (id === m.result ? m[was] : [id]));
  for (const m of merges) if (m.gone.every((id) => before.has(id) && !now.has(id))) out = out.map((id) => (m.gone.includes(id) ? m.result : id));
  return out.filter((id, i) => out.indexOf(id) === i);
}

/** The selected layers that are still there; a copy that is gone (undone, refused) gives its place to its source. */
function stillSelected(selected: string[], ids: Set<string>): string[] {
  const kept = selected.map((id) => {
    let at: string | undefined = id;
    while (at && !ids.has(at)) at = copies.get(at);
    return at;
  });
  return kept.filter((id, i): id is string => !!id && kept.indexOf(id) === i);
}

/** After a delete the layer below is selected, as in Photoshop; the bottom layer going selects the new bottom. */
function selectionAfterDelete(state: AppState, id: string): Partial<AppState> {
  const order = orderOf(state.doc?.layers ?? []);
  const layer = order.byId.get(id);
  if (!layer) return {};
  const gone = new Set(order.block(layer).map((l) => l.id));
  const selectedIds = state.selectedIds.filter((s) => !gone.has(s));
  if (selectedIds.length) return selectedIds.length === state.selectedIds.length ? {} : { selectedIds, selectedId: selectedIds[selectedIds.length - 1] };
  // in its own group, whose row is next when nothing is left in it
  const siblings = order.of(groupOf(layer));
  const at = siblings.indexOf(layer);
  const next = (siblings[at - 1] ?? siblings[at + 1])?.id ?? (groupOf(layer) || null);
  return next ? { selectedIds: [next], selectedId: next } : { selectedIds: [], selectedId: null };
}

/** The layers each group was last made of, or gave up when ungrouped: selected in its place when it goes, by an undo or a redo. */
const madeOf = new Map<string, string[]>();

/** Layer ids across the groups that came or went between two documents, what they hold staying: a group that went
 *  gives its place to that, and one that comes back takes its place. */
function acrossGroups(ids: string[], before: Set<string>, now: Set<string>): string[] {
  let out = ids;
  for (const [group, inside] of madeOf) {
    if (before.has(group) && !now.has(group)) out = out.flatMap((id) => (id === group ? inside : [id]));
    else if (now.has(group) && !before.has(group) && inside.length && inside.every((id) => out.includes(id))) out = [...out.filter((id) => !inside.includes(id)), group];
  }
  return out;
}

/** A group just made is selected, and what an ungrouped one held. */
function regrouped(state: AppState, cmd: Command): Partial<AppState> {
  if (cmd.op === "group" && cmd.id) {
    madeOf.set(cmd.id, state.selectedIds.filter((id) => cmd.ids.includes(id)));
    return chosen(state, [cmd.id]);
  }
  if (cmd.op !== "ungroup" || !state.selectedIds.includes(cmd.id)) return {};
  const inside = orderOf(state.doc!.layers).of(cmd.id).map((l) => l.id);
  madeOf.set(cmd.id, inside);
  return chosen(state, [...state.selectedIds.filter((id) => id !== cmd.id && !inside.includes(id)), ...inside]);
}

function applyState(state: AppState, msg: StateMessage): Partial<AppState> {
  // A reply to an older edit: newer local edits are still in flight, and applying it would snap them back.
  // What it made is still selected once the newer edits land (a stroke right after its new pixel layer).
  // (A copy the page named was selected when it was made.)
  // Layers gone for one that was there before: a merge.
  const now = new Set(msg.doc.layers.map((l) => l.id));
  const gone = (state.doc?.layers ?? []).filter((l) => !now.has(l.id)).map((l) => l.id);
  const merged = !!msg.created && gone.length > 0 && !!state.doc?.layers.some((l) => l.id === msg.created);
  const made = msg.created && copies.has(msg.created) && !merged ? undefined : msg.created;
  // `picks`: the user's selections when it was asked for. One made since is left alone.
  const asked = (msg.ack === undefined ? undefined : sentAt.get(msg.ack)) ?? state.picks;
  if (msg.ack !== undefined) for (const seq of sentAt.keys()) if (seq <= msg.ack) sentAt.delete(seq);
  if (msg.ack !== undefined && msg.ack < state.lastSeq) return made ? { madeLate: { id: made, picks: asked } } : {};
  // an earlier merge of one of these layers was undone, and with this edit it cannot come back
  if (merged) merges = [...merges.filter((m) => !m.gone.some((id) => gone.includes(id))), { result: msg.created!, gone, selected: state.selectedIds, solo: state.solo }];
  const had = new Set(state.doc?.layers.map((l) => l.id));
  const ids = now;
  const late = made ? { id: made, picks: asked } : state.madeLate;
  const created = late && ids.has(late.id) ? late.id : undefined;
  const again = copiesAgain(state, msg);
  // (a group made of layers that were there shows no more than they do)
  const news = created && !msg.doc.layers.some((l) => l.group === created) ? [created] : created ? [] : again;
  let selectedIds = stillSelected(acrossGroups(acrossMerges(state.selectedIds, had, ids, "selected"), had, ids), ids);
  if (msg.select && ids.has(msg.select)) selectedIds = [msg.select];
  else if (created && late!.picks === state.picks) selectedIds = [created];
  else if (again.length && redoAt === state.picks) selectedIds = again;
  else if (!selectedIds.length && msg.doc.layers.length) selectedIds = [msg.doc.layers[msg.doc.layers.length - 1].id];
  const selectedId = selectedIds.length ? selectedIds[selectedIds.length - 1] : null;
  const replaced = !state.doc || state.project.path !== msg.project.path || canvasChanged(state.doc, msg.doc);
  return {
    doc: msg.doc,
    // the selection is the document's: an undo or redo brings back the one it had
    selection: sameSelection(state.selection, msg.doc.selection ?? null) ? state.selection : (msg.doc.selection ?? null),
    renderKeys: msg.renderKeys,
    maskKeys: msg.maskKeys,
    anchors: msg.anchors ?? {},
    trainStates: msg.trainStates ?? {},
    undo: msg.undo,
    project: msg.project,
    recovery: msg.recovery ?? null,
    lastAck: Math.max(state.lastAck, msg.ack ?? 0),
    stepsDone: Math.max(state.stepsDone, msg.stepped ?? 0),
    selectedId,
    selectedIds,
    // a deleted layer leaves the solo; a new one joins it, so what was just made can be seen
    solo: soloAfter(acrossMerges(state.solo, had, ids, "solo"), ids, news),
    ...(state.message?.kind === "info" && state.message.text.startsWith(MERGING) ? { message: null } : {}),
    madeLate: null,
    needsFit: state.needsFit || replaced,
    selectedEffect: effectAfter(state.selectedEffect, msg),
    // another project: its layers' ids may be the last one's, but not their runs
    ...(state.doc && state.project.path !== msg.project.path ? { gradHists: {} } : {}),
  };
}

/** A newly added effect (one the engine reports it created) becomes its layer's selected one. */
function effectAfter(selected: Record<string, string>, msg: StateMessage): Record<string, string> {
  const owner = msg.created ? msg.doc.layers.find((l) => (l.effects ?? []).some((e) => e.id === msg.created)) : undefined;
  return owner ? { ...selected, [owner.id]: msg.created! } : selected;
}

/** What a merge that takes a while says; the engine adds how far it is. Gone once it is done. */
export const MERGING = "Merging…";

/** The layers each merge asked for here takes away, oldest first: how the canvas tells them from a layer painted on meanwhile. */
export const mergeGroups: string[][] = [];

/** Whether a merge is under way: until its reply is in, the document here is the one from before it. */
export const isMerging = ({ merging, lastSeq, lastAck }: AppState): boolean => !!merging && merging.seq <= lastSeq && lastAck < merging.seq;

/** The keys under which a command names a layer: the one it changes, goes beside or in, or reads from. */
const NAMING = new Set(["id", "above", "below", "group", "layer"]);

/** Whether a command names one of these layers. */
function names(value: unknown, ids: string[]): boolean {
  if (!value || typeof value !== "object") return false;
  if (Array.isArray(value)) return value.some((v) => (typeof v === "string" ? ids.includes(v) : names(v, ids)));
  // (place_layers has the placements under the layers' ids)
  return Object.entries(value).some(([key, v]) => ids.includes(key) || (typeof v === "string" ? NAMING.has(key) && ids.includes(v) : names(v, ids)));
}

/** Whether the merge under way keeps these layers from being worked on, saying so. What is done to them
 * would be lost: the result is drawn from them as they were, and only one of their ids is left after it. */
export function heldByMerge(ids: (string | null | undefined)[]): boolean {
  const state = useApp.getState();
  if (!isMerging(state) || !ids.some((id) => !!id && state.merging!.ids.includes(id))) return false;
  state.notify(MERGING, "info");
  return true;
}

function soloAfter(solo: string[], ids: Set<string>, created: string[]): string[] {
  const kept = solo.filter((id) => ids.has(id));
  const next = kept.length ? [...kept, ...created.filter((id) => !kept.includes(id))] : kept;
  return next.length === solo.length && next.every((id, i) => id === solo[i]) ? solo : next;
}

function canvasChanged(a: Doc, b: Doc): boolean {
  return a.canvas.width_px !== b.canvas.width_px || a.canvas.height_px !== b.canvas.height_px;
}

export const useApp = create<AppState>()((set, get) => ({
  connected: false,
  doc: null,
  renderKeys: {},
  anchors: {},
  trainStates: {},
  targetView: "both",
  setTargetView: (targetView) => set({ targetView }),
  maskKeys: {},
  undo: EMPTY_UNDO,
  project: { path: null, name: "Untitled", dirty: false },
  recovery: null,
  presets: [],
  blendModes: [],
  training: null,
  trainHistory: [],
  trainEvents: [],
  gradHists: {},
  forgetGradHist: (layerId) => set((state) => ({ gradHists: Object.fromEntries(Object.entries(state.gradHists).filter(([id]) => id !== layerId)) })),
  trainCaps: { style: false, text: false },
  effectCatalogue: {},
  recent: [],
  locks: {},
  clearLocks: (layerId) => set((state) => ({ locks: Object.fromEntries(Object.entries(state.locks).filter(([key]) => !key.startsWith(`${layerId}/`))) })),
  toggleLock: (key) =>
    set((state) => {
      const locks = { ...state.locks };
      if (locks[key]) delete locks[key];
      else locks[key] = true;
      return { locks };
    }),

  selectedId: null,
  selectedIds: [],
  viewport: { cx: 0, cy: 0, zoom: 200 },
  viewSize: { width: 0, height: 0 },
  needsFit: true,
  tool: "move",
  transforming: false,
  transformEdit: null,
  setTransforming: (on) => {
    if (on && heldByMerge(get().selectedIds)) return;
    set((now) => {
      const over = on ? quickOff(now) : {}; // Quick mask ends, and gives its tool back
      const state = { ...now, ...over };
      if (!on) return { transforming: false, transformEdit: null, tool: state.transformEdit?.tool ?? state.tool };
      // with a tool that marks the canvas, a press would paint, fill or select instead of grabbing the box
      const aside = BOX_TOOLS.has(state.tool) ? undefined : (state.transformEdit?.tool ?? state.tool);
      return { ...over, transforming: true, tool: aside ? "move" : state.tool, transformEdit: { gesture: newGestureId(), held: takeHold(state.doc ?? { layers: [] } as unknown as Doc, state.selectedIds), tool: aside } };
    });
  },
  cancelTransform: () => {
    const edit = get().transformEdit;
    // the same gesture, back where it began: the engine keeps no undo step for it
    for (const cmd of edit ? putBack(edit.held) : []) get().sendCmd(cmd, edit!.gesture);
    set((state) => ({ transforming: false, transformEdit: null, tool: edit?.tool ?? state.tool }));
  },
  theme: "darkroom",
  status: null,
  message: null,
  exporting: null,

  lastSeq: 0,
  merging: null,
  madeLate: null,
  picks: 0,
  keepSelection: () => set((state) => ({ picks: state.picks + 1 })),
  lastAck: 0,
  gestures: 0,
  settleAt: 0,

  receive: (msg) => {
    switch (msg.type) {
      case "state":
        // first, and whatever the state's age: each says only what changed since the one before
        if (msg.history) receiveHistory(msg.history);
        set((state) => applyState(state, msg));
        break;
      case "meta": {
        // meta comes again on every preset save or delete: an unchanged catalogue stays the same
        // object, so nothing that holds it (the shaders built from it) is rebuilt
        const catalogue: Record<string, EffectSpec> = Object.fromEntries((msg.effects ?? []).map((e) => [e.kind, e]));
        const same = JSON.stringify(catalogue) === JSON.stringify(get().effectCatalogue);
        set({ presets: msg.presets, blendModes: msg.blendModes, trainCaps: msg.train ?? { style: false, text: false }, recent: msg.recent ?? [], ...(same ? {} : { effectCatalogue: catalogue }) });
        break;
      }
      case "train_status": {
        const { type: _type, history, reset, events, ...status } = msg;
        set((state) => ({
          training: status.status === "idle" || !status.layer ? null : ({ ...state.training, ...status } as TrainStatus),
          trainHistory: reset ? history : state.trainHistory.concat(history),
          trainEvents: events ?? state.trainEvents,
          gradHists: status.grads && status.layer ? { ...state.gradHists, [status.layer]: status.grads } : state.gradHists,
        }));
        break;
      }
      case "keys": // a training preview: only the pictures changed, not the document
        set({ renderKeys: msg.renderKeys, maskKeys: msg.maskKeys });
        break;
      case "step_pictures":
        receivePictures(msg.pictures);
        break;
      case "error":
        if (msg.quiet) {
          // an edit or a picture that failed: the engine logged it; the user is not interrupted
          console.warn(`engine: ${msg.message}`);
          set((state) => ({ lastAck: Math.max(state.lastAck, msg.ack ?? 0) }));
          break;
        }
        set((state) => ({ message: { text: msg.message, kind: "error" }, exporting: null, lastAck: Math.max(state.lastAck, msg.ack ?? 0) }));
        break;
      case "notice":
        set({ message: { text: msg.message, kind: msg.kind } });
        break;
      case "export_progress":
        set({ exporting: { stage: msg.stage, done: msg.done, total: msg.total } });
        break;
      case "export_done":
        set({ exporting: null, message: { text: `Exported ${msg.path}`, kind: "info" } });
        break;
      case "export_cancelled":
        set({ exporting: null, message: { text: "Export cancelled", kind: "info" } });
        break;
      default:
        break;
    }
  },

  sendCmd: (cmd, gesture) => {
    const first = get();
    if (!first.doc) return;
    // a setting changed on one of several selected layers is changed on all of them, as one undo step
    const cmds = fanOut(cmd, first.selectedIds, first.doc.layers);
    // places in the list are other places once layers are gone from it
    if (isMerging(first) && first.merging!.ids.length && cmds.some((c) => c.op === "move_layer" || names(c, first.merging!.ids))) return first.notify(MERGING, "info");
    // a selection goes with its layer's pixels when the layer is moved, scaled or turned, in the same undo step
    const after = cmds.reduce(applyLocal, first.doc);
    // (one the engine is still working out stays where it will be)
    const followed = cmd.op === "set_selection" || selectionComing(first) ? first.selection : selectionAfterDoc(first.selection, first.doc, after, first.selectedId);
    if (followed !== first.selection) cmds.push({ op: "set_selection", selection: followed, label: "Move selection" });
    const shared = gesture ?? (cmds.length > 1 ? newGestureId() : undefined);
    for (const each of cmds) {
      const state = get();
      const seq = state.lastSeq + 1;
      set({ doc: applyLocal(state.doc!, each), lastSeq: seq, ...(each.op === "remove_layer" ? selectionAfterDelete(state, each.id) : {}), ...(each.op === "set_selection" && { selection: each.selection }), ...((each.op === "set_selection" || each.op === "select_pixels" || (each.op === "paint" && each.on === "selection")) && { selectionSent: seq }), ...((each.op === "select_pixels" || (each.op === "paint" && each.on === "selection")) && { selecting: seq }), ...(REGROUPING.test(each.op) && { layersSent: seq }), ...(each.op === "duplicate_layers" ? withCopies(state, each.copies) : {}), ...regrouped(state, each) });
      sentAt.set(seq, state.picks);
      sender(shared ? { type: "cmd", seq, cmd: each, gesture: shared } : { type: "cmd", seq, cmd: each });
    }
  },

  send: (message) => sender(message),
  select: (id, mode = "only") =>
    set((state) => {
      if (id === null) return chosen(state, []);
      const order = unfolded(state.doc?.layers ?? []).map((layer) => layer.id); // a run is of the rows that show
      return chosen(state, pickLayers(order, state.selectedIds, state.selectedId, id, mode));
    }),
  setMain: (id) => set((state) => (state.selectedIds.includes(id) ? chosen(state, [...state.selectedIds.filter((i) => i !== id), id]) : {})),
  setViewport: (viewport) => set({ viewport, settleAt: Date.now() + SETTLE_MS, needsFit: false }),
  // the view keeps its place as the space for it changes (see viewAfterResize); a fit still to come is left to it
  setViewSize: (width, height) =>
    set((state) => ({
      viewSize: { width, height },
      settleAt: Date.now() + SETTLE_MS,
      ...(state.doc && !state.needsFit ? { viewport: viewAfterResize(state.doc, state.viewport, state.viewSize, { width, height }) } : {}),
    })),
  requestFit: () => set({ needsFit: true }),
  setTool: (tool) =>
    set((s) => {
      if (s.quick) return staysQuick(tool) ? { tool } : { ...quickOff(s), tool }; // another tool ends Quick mask
      // choosing a tool leaves transform mode and puts an armed eyedropper away; the brush picked
      // on a live layer paints its mask
      const on = marks(tool) ? brushOnPick(selectedLayer(s), s.brush.on) : s.brush.on;
      return { tool, transforming: false, transformEdit: null, eyedropper: null, brush: on === s.brush.on ? s.brush : { ...s.brush, on, erase: on === "mask" } };
    }),
  brush: { ...DEFAULT_BRUSH },
  setBrush: (patch) => set((state) => ({ brush: { ...state.brush, ...patch } })),
  selection: null,
  setSelection: (selection, label, gesture) => {
    const s = get();
    set({ selection, lastSelection: selection ? s.lastSelection : s.selection ?? s.lastSelection });
    if (s.doc) s.sendCmd({ op: "set_selection", selection, label: label ?? (selection ? "Select" : "Deselect") }, gesture);
  },
  marqueeShape: "rect",
  setMarqueeShape: (marqueeShape) => set({ marqueeShape }),
  marqueeOp: "new",
  setMarqueeOp: (marqueeOp) => set({ marqueeOp }),
  quick: null,
  selecting: 0,
  stepsAsked: 0,
  stepsDone: 0,
  stepSelecting: 0,
  selectionSent: 0,
  stepRegrouping: 0,
  layersSent: 0,
  goStep: (message) => {
    const { stepsAsked, stepsDone, lastAck, selectionSent, layersSent } = get();
    const step = stepsAsked + 1;
    const passes = (what: "selects" | "regroups") => mayPass(what, useHistory.getState(), step - stepsDone, message.type === "jump" ? message.step : undefined);
    set({ stepsAsked: step, ...((lastAck < selectionSent || passes("selects")) && { stepSelecting: step }), ...((lastAck < layersSent || passes("regroups")) && { stepRegrouping: step }) });
    sender({ ...message, asked: step });
  },
  lastSelection: null,
  copiedFrom: null,
  eyedropper: null,
  setEyedropper: (eyedropper) => set({ eyedropper }),
  fill: { ...DEFAULT_FILL },
  setFill: (patch) => set((state) => ({ fill: { ...state.fill, ...patch } })),
  maskView: null,
  panelTab: "network",
  setPanelTab: (panelTab) => set({ panelTab }),
  weightsOpen: false,
  setWeightsOpen: (weightsOpen) => set({ weightsOpen }),
  weightsMode: "w",
  setWeightsMode: (weightsMode) => set({ weightsMode }),
  selectedEffect: {},
  selectEffect: (layerId, effectId) => set((state) => ({ selectedEffect: { ...state.selectedEffect, [layerId]: effectId } })),
  showTraining: () =>
    set((state) => {
      const id = state.training?.layer;
      if (!id || !state.doc?.layers.some((l) => l.id === id)) return {};
      return { ...chosen(state, [id]), panelTab: "train" };
    }),
  setMaskView: (maskView) => set({ maskView }),
  solo: [],
  setSolo: (solo) => set({ solo }),
  maskOverlay: true,
  setMaskOverlay: (maskOverlay) => set({ maskOverlay }),
  setTheme: (theme) => set({ theme }),
  setStatus: (status) => set({ status }),
  // (an undo asked for without a connection, or as it went, is not answered)
  setConnected: (connected) => set((state) => ({ connected, stepsDone: state.stepsAsked })),
  notify: (text, kind = "info") => set({ message: { text, kind } }),
  clearMessage: () => set({ message: null }),
  beginExport: () => set({ exporting: { stage: "image", done: 0, total: 0 } }),
  holdGesture: () => {
    set((state) => ({ gestures: state.gestures + 1 }));
    let held = true;
    return () => {
      if (!held) return;
      held = false;
      set((state) => ({ gestures: Math.max(0, state.gestures - 1), settleAt: Date.now() + SETTLE_MS }));
    };
  },
}));

/** Tools a press of which the transform box can take: the rest are set aside while transforming. */
const BOX_TOOLS: ReadonlySet<Tool> = new Set(["move", "hand"]);

export function selectedLayer(state: AppState): Layer | null {
  return state.doc?.layers.find((l) => l.id === state.selectedId) ?? null;
}

/** Every selected layer, in stack order. */
export function selectedLayers(state: AppState): Layer[] {
  return state.doc?.layers.filter((l) => state.selectedIds.includes(l.id)) ?? [];
}

let gestureCounter = 0;
/** A fresh id that groups the edits of one drag or scrub into a single undo step. */
export function newGestureId(): string {
  gestureCounter += 1;
  return `g${Date.now().toString(36)}-${gestureCounter}`;
}

