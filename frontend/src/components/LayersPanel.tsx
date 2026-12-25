// The layer stack, top layer first. Everything here except adding a layer is instant: it only
// changes how cached rasters are composited.
import { isText } from "../text/model";
import { convertLabel, convertText } from "../text/convert";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ButtonHTMLAttributes, type CSSProperties, type HTMLAttributes, type ReactNode, type RefObject } from "react";
import { createPortal } from "react-dom";
import { chooseImages, onFrame, send } from "../net/socket";
import { placeMenu } from "../place";
import type { Command, Layer } from "../protocol";
import { helpAttrs } from "../kit/help";
import { canvasRect } from "../render/scheduler";
import { drawOwnLook, lookKey, rawPicture, type RawPicture } from "../render/ownLook";
import { thumbAsk } from "../render/thumbs";
import { isSoloing, soloShows, toggleSolo } from "../solo";
import { copySource, newGestureId, paints, useApp } from "../state/store";
import { Icon } from "../effects/icons";
import { hasPixels, layerKind } from "../layers/kinds";
import { showingArtwork, toMerge } from "../layers/merge";
import { pressRow, useRowDrag } from "../layers/rowDrag";
import { groupsAround, isGroup, isLowest, mustIsolate, orderOf, PASS_THROUGH, shownBlend, unfolded } from "../layers/tree";
import { TextThumb } from "../text/CharacterBar";
import { afterTransform, applyMask, chooseTool, deleteSelected, duplicateSelected, groupSelected, mergeSelected, mergeVisible, rasterize, selectPixels, stampVisible, ungroupSelected } from "../actions";
import { ctrlOver, pickPixels } from "../layers/pickPixels";
import { liveRun, trainingMark } from "../training";
import { BlendPicker } from "./BlendPicker";
import { IconButton, pretty, Segmented } from "./controls";
import { ApplyMaskIcon, BrushIcon, ClipIcon, CopyIcon, DeleteMaskIcon, EyeIcon, FoldIcon, FolderIcon, GoToIcon, ImageIcon, MarqueeIcon, MaskIcon, MergeIcon, MergeVisibleIcon, PixelsIcon, StampIcon, StopIcon, PlusIcon, TargetIcon, TrashIcon, TypeIcon, UngroupIcon } from "./icons";

const THUMB = 40;

/** The layer's small picture. `view` names where it is shown, so two views of one layer are both drawn. */
/** `painting`: the brush paints this picture (outlined). `onPick`: a click on it picks it to paint. */
/** The fx marker's help and handlers: click turns the layer's effects on or off, right-click switches them all on. */
export function fxMarkerProps(layer: Pick<Layer, "id" | "effects_on">, sendCmd: (cmd: Command) => void): ButtonHTMLAttributes<HTMLButtonElement> {
  const set = (on: boolean) => sendCmd({ op: "set_layer", id: layer.id, props: { effects_on: on } });
  return {
    ...helpAttrs("Effects", layer.effects_on ? "Effects on: click to turn them all off." : "Effects off: click to turn them on.", "Click switches · Right-click resets to on"),
    onClick: (e) => {
      e.stopPropagation();
      set(!layer.effects_on);
    },
    onContextMenu: (e) => {
      e.preventDefault();
      e.stopPropagation(); // not the layer's own menu
      set(true);
    },
  };
}

/** What turns the effects of the clicked layer, and of the others selected with it, off or on: the way the clicked one goes. */
export function effectsCommands(layers: Layer[], selected: string[], layer: Layer): Command[] {
  const on = !layer.effects_on;
  const ids = selected.includes(layer.id) ? selected : [layer.id];
  return layers.filter((l) => ids.includes(l.id) && l.effects.length && l.effects_on !== on).map((l) => ({ op: "set_layer", id: l.id, props: { effects_on: on } }));
}

/** The blend mode's help and reset: right-click resets it to Normal, a group's to Pass through. `one`: the group
 *  has to be one picture whatever its mode. */
export function blendProps(layer: Pick<Layer, "id" | "blend" | "kind">, sendCmd: (cmd: Command) => void, one = false): HTMLAttributes<HTMLElement> {
  const group = layer.kind === "group";
  const start = group ? PASS_THROUGH : "normal";
  const help = !group ? "How the layer mixes with the layers below it." : one ? "Normal while the group has effects or clipping: those need the group as one picture." : "Pass through: members blend with the layers below. Any other mode blends the group as one picture.";
  return {
    ...helpAttrs("Blend mode", help, `Arrow keys step through the modes · Right-click resets to ${pretty(start)}`),
    onContextMenu: (e) => {
      e.preventDefault();
      if (layer.blend !== start) sendCmd({ op: "set_layer", id: layer.id, props: { blend: start } });
    },
  };
}

/** The opacity's help and reset: right-click resets it to 100%. */
export function opacityProps(layer: Pick<Layer, "id" | "opacity">, sendCmd: (cmd: Command) => void): HTMLAttributes<HTMLElement> {
  return {
    ...helpAttrs("Opacity", "How much of the layer shows.", "Drag · Right-click resets to 100%"),
    onContextMenu: (e) => {
      e.preventDefault();
      if (layer.opacity !== 1) sendCmd({ op: "set_layer", id: layer.id, props: { opacity: 1 } });
    },
  };
}

/** The last small picture of each layer. */
const lastThumbs = new Map<string, RawPicture>();

export function Thumb({ layer, view = "list", painting, onPick, attrs }: { layer: Layer; view?: string; painting?: boolean; onPick?: () => void; attrs?: HTMLAttributes<HTMLElement> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const raw = useRef<RawPicture | null>(lastThumbs.get(layer.id) ?? lastThumbs.get(copySource(layer.id) ?? "") ?? null); // a new copy shows its source's until its own is here
  const [got, setGot] = useState(0);
  const look = lookKey(layer, Infinity, !!raw.current?.transform); // a thumbnail carries its placement: a drag does not redraw it
  const catalogue = useApp((s) => s.effectCatalogue);
  const key = useApp((s) => s.renderKeys[layer.id]);
  const busy = useApp((s) => s.gestures > 0);
  const doc = useApp((s) => s.doc);
  const aspect = doc ? doc.canvas.width_px / doc.canvas.height_px : 1;
  const width = aspect >= 1 ? THUMB : Math.max(8, Math.round(THUMB * aspect));
  const height = aspect >= 1 ? Math.max(8, Math.round(THUMB / aspect)) : THUMB;

  useEffect(() => {
    if (!doc || !key || busy) return;
    const ask = thumbAsk(layer.id, view);
    const off = onFrame("thumb", (frame) => {
      if (!ask.takes(frame.header)) return;
      raw.current = rawPicture(frame);
      lastThumbs.set(layer.id, raw.current);
      setGot((n) => n + 1);
    });
    // wait for the big render to go first; thumbnails are the least urgent thing on screen
    const timer = window.setTimeout(() => send({ type: "render", layer: layer.id, kind: "thumb", region: { ...canvasRect(doc), width, height }, req: ask.req, slot: ask.slot }), 300);
    return () => {
      window.clearTimeout(timer);
      off();
    };
  }, [key, busy, width, height]); // eslint-disable-line react-hooks/exhaustive-deps

  // the layer's effects are added here, as the canvas adds them: an edit shows at once
  useEffect(() => drawOwnLook(ref.current, raw.current, layer), [got, look, catalogue]); // eslint-disable-line react-hooks/exhaustive-deps

  return <canvas ref={ref} className="layer-thumb" width={width} height={height} data-painting={painting || undefined} onClick={onPick} {...attrs} />;
}

// Press on an eye, solo dot or target and drag over the others: every row passed takes the first one's new state.
type SweepKind = "visible" | "solo" | "target";
let sweep: { kind: SweepKind; value: boolean; gesture: string } | null = null;
if (typeof window !== "undefined") window.addEventListener("pointerup", () => (sweep = null));

const SWEEP_KEYS = "Click switches · Press and drag across rows to set several";

/** `title` is the short name on the button; `help` is what the help bar adds. */
function SweepButton({ kind, on, apply, title, help, keys = SWEEP_KEYS, className = "icon-button", children }: { kind: SweepKind; on: boolean; apply: (value: boolean, gesture: string) => void; title: string; help: string; keys?: string; className?: string; children: React.ReactNode }) {
  return (
    <button
      type="button"
      className={className}
      aria-label={title}
      {...helpAttrs(title, help, keys)}
      aria-pressed={kind === "visible" ? undefined : on}
      data-active={(kind !== "visible" && on) || undefined}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.stopPropagation(); // not a click on the row: the selection stays where it is
        sweep = { kind, value: !on, gesture: newGestureId() };
        apply(sweep.value, sweep.gesture);
      }}
      onPointerEnter={() => {
        if (sweep && sweep.kind === kind && on !== sweep.value) apply(sweep.value, sweep.gesture);
      }}
      onClick={(e) => {
        e.stopPropagation(); // nor an Alt-click on the row, which clips the layer
        if (e.detail === 0) apply(!on, newGestureId()); // from the keyboard
      }}
    >
      {children}
    </button>
  );
}

const SELECT_KEYS = "`Ctrl`-click selects its pixels: `Shift` adds, `Alt` subtracts, both intersect";

const KIND_LABEL = { cppn: "CPPN", pixels: "Pixel", image: "Image", text: "Text", group: "Group" } as const;

/** The right-click menu of a layer row. */
export function RowMenu({ layer, at, onClose }: { layer: Layer; at: { x: number; y: number }; onClose: () => void }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const setBrush = useApp((s) => s.setBrush);
  const maskView = useApp((s) => s.maskView);
  const setMaskView = useApp((s) => s.setMaskView);
  const transforming = useApp((s) => s.transforming); // delete and merge are greyed out during a free transform
  const layers = useApp((s) => s.doc?.layers) ?? [];
  const selected = useApp((s) => s.selectedIds);
  const shown = showingArtwork(layers).length;
  const group = isGroup(layer);
  useEffect(() => {
    const close = () => onClose();
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopImmediatePropagation(); // only the menu closes: solos and the tool stay as they are
      onClose();
    };
    window.addEventListener("pointerdown", close);
    window.addEventListener("blur", close);
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("pointerdown", close);
      window.removeEventListener("blur", close);
      window.removeEventListener("keydown", key, true);
    };
  }, [onClose]);
  const item = (icon: ReactNode, label: string, action: () => void, opts: { disabled?: boolean; danger?: boolean; keys?: string; help?: string } = {}) => (
    <li role="none">
      <button
        type="button"
        role="menuitem"
        className={opts.danger ? "menu-danger" : undefined}
        disabled={opts.disabled}
        {...(opts.help && helpAttrs(label, opts.help))}
        onClick={() => {
          action();
          onClose();
        }}
      >
        <span className="menu-icon-label">
          {icon}
          <span className="menu-label">{label}</span>
        </span>
        {opts.keys && <kbd>{opts.keys}</kbd>}
      </button>
    </li>
  );
  const paintMask = () => {
    chooseTool("brush", () => setBrush({ on: "mask", erase: true }));
  };
  // Opens at the pointer, then moves before it is shown so that none of it is off the window.
  const ref = useRef<HTMLUListElement>(null);
  const [place, setPlace] = useState<{ x: number; y: number } | null>(null);
  useLayoutEffect(() => {
    const box = ref.current!.getBoundingClientRect();
    setPlace(placeMenu(at, { width: box.width, height: box.height }, { width: window.innerWidth, height: window.innerHeight }));
  }, [at.x, at.y]);
  return (
    <ul
      ref={ref}
      className="menu-list context-menu"
      role="menu"
      style={{ left: (place ?? at).x, top: (place ?? at).y, visibility: place ? "visible" : "hidden" }}
      onPointerDown={(e) => e.stopPropagation()}
    >
      {layer.mask ? (
        <>
          {item(<BrushIcon />, "Paint mask", paintMask)}
          {item(<EyeIcon off={maskView === layer.id} />, maskView === layer.id ? "Hide mask" : "Show mask", () => setMaskView(maskView === layer.id ? null : layer.id))}
          {!group && item(<ApplyMaskIcon />, "Apply mask", () => applyMask(layer.id))}
          {item(<DeleteMaskIcon />, "Delete mask", () => sendCmd({ op: "set_mask", id: layer.id, mask: null }))}
        </>
      ) : (
        item(<MaskIcon />, "Add mask", paintMask)
      )}
      {item(<ClipIcon />, layer.clip ? "Release" : "Clip", () => sendCmd({ op: "set_layer", id: layer.id, props: { clip: !layer.clip } }), { disabled: isLowest(layers, layer) && !layer.clip, keys: "Alt+click" })}
      {layer.effects.length > 0 &&
        item(<Icon name="fx" size={16} />, layer.effects_on ? "Turn off effects" : "Turn on effects", () => {
          const gesture = newGestureId(); // one undo step, however many layers are selected
          for (const cmd of effectsCommands(layers, selected, layer)) sendCmd(cmd, gesture);
        })}
      {item(<MarqueeIcon />, "Select pixels", () => selectPixels(layer.id, "layer"), { keys: "Ctrl+click" })}
      {!group && !hasPixels(layer) && item(<PixelsIcon />, "Rasterize", () => rasterize(layer.id))}
      {isText(layer) && item(<TypeIcon />, convertLabel(layer), () => convertText(layer))}
      <li role="separator" className="menu-sep" />
      {item(<FolderIcon />, "Group", groupSelected, { keys: "Ctrl+G", disabled: transforming, help: "Puts the selected layers in a new group." })}
      {group && item(<UngroupIcon />, "Ungroup", ungroupSelected, { keys: "Ctrl+Shift+G", disabled: transforming, help: "Takes the layers out and drops the group with its blend, opacity, mask and effects." })}
      <li role="separator" className="menu-sep" />
      {item(<MergeIcon />, "Merge", mergeSelected, { keys: "Ctrl+E", disabled: transforming || !toMerge(layers, selected).length, help: selected.length > 1 ? "The selected layers become one pixel layer. Hidden ones stay." : group ? "The group becomes one pixel layer. Its hidden layers are dropped." : "This layer and the one below it become one pixel layer." })}
      {item(<MergeVisibleIcon />, "Merge visible", mergeVisible, { keys: "Ctrl+Shift+E", disabled: transforming || shown < 2, help: "Everything showing becomes one pixel layer. Hidden layers and targets stay." })}
      {item(<StampIcon />, "Stamp visible", stampVisible, { keys: "Ctrl+Alt+Shift+E", disabled: transforming || !shown, help: "A new pixel layer of everything showing, on top. The layers stay." })}
      <li role="separator" className="menu-sep" />
      {item(<TrashIcon />, selected.length > 1 ? "Delete layers" : group ? "Delete group" : "Delete layer", deleteSelected, { danger: true, keys: "Delete", disabled: transforming })}
    </ul>
  );
}

function Row({ layer, layers }: { layer: Layer; layers: Layer[] }) {
  const selected = useApp((s) => s.selectedIds.includes(layer.id));
  const main = useApp((s) => s.selectedId === layer.id);
  // the selected layer is kept in sight: a new one ("+"), or one picked from elsewhere
  const rowRef = useRef<HTMLLIElement>(null);
  useEffect(() => {
    if (main) rowRef.current?.scrollIntoView({ block: "nearest" });
  }, [main]);
  const sendCmd = useApp((s) => s.sendCmd);
  const select = useApp((s) => s.select);
  const setBrush = useApp((s) => s.setBrush);
  const maskShown = useApp((s) => s.maskView === layer.id);
  const brushOn = useApp((s) => s.brush.on);
  // which of this layer's pictures the brush paints: outlined while the brush is the tool
  const paintingOn = useApp((s) => (paints(s.tool) && !s.quick && s.selectedId === layer.id && layer.mask ? s.brush.on : null));
  const training = useApp((s) => trainingMark(s.training, layer.id));
  const muted = useApp((s) => !!s.doc && isSoloing(s.doc, s.solo) && !soloShows(s.doc.layers, s.solo, layer));
  const soloed = useApp((s) => s.solo.includes(layer.id));
  const maskKey = useApp((s) => s.maskKeys[layer.id]);
  const setMaskView = useApp((s) => s.setMaskView);
  const [renaming, setRenaming] = useState(false);
  const dragged = useRowDrag((s) => !!s.drag?.ids.includes(layer.id));
  const into = useRowDrag((s) => s.drag?.land?.into === layer.id);
  const lands = useRowDrag((s) => s.drag?.land?.lands === layer.id);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const setProp = (prop: "visible" | "target") => (value: boolean, gesture: string) => sendCmd({ op: "set_layer", id: layer.id, props: { [prop]: value } }, gesture);
  // what the layer is, shown as a coloured tag and stripe; a training target (any kind) gets a red row and a Target tag beside it
  const kind = layerKind(layer);
  const around = orderOf(layers).above(layer);
  const group = isGroup(layer) ? layer : null;
  const lowest = isLowest(layers, layer);
  const held = group ? orderOf(layers).of(layer.id).length : 0;
  const about = layer.clip && !lowest ? "Clipped to the layer below: shows only where it does." : `${group ? `Group of ${held}` : `${KIND_LABEL[kind]} layer`}${layer.target ? ", training target" : ""}.`;
  const fold = (all: boolean) => {
    if (!group) return;
    const groups = [group, ...(all ? orderOf(layers).flat(group.id).filter(isGroup) : [])];
    for (const g of groups) if (g.folded === group.folded) sendCmd({ op: "fold_group", id: g.id, folded: !group.folded });
  };

  return (
    <li
      className="layer-row"
      data-selected={selected || undefined}
      data-main={main || undefined}
      data-id={layer.id}
      data-hidden={!layer.visible || undefined}
      data-under-hidden={around.some((g) => !g.visible) || undefined}
      data-target={layer.target || undefined}
      data-kind={kind}
      data-training={training || undefined}
      data-solo={soloed || undefined}
      data-muted={muted || undefined}
      data-clip={(layer.clip && !lowest) || undefined}
      data-dragging={dragged || undefined}
      data-into={into || undefined}
      data-lands={lands || undefined}
      ref={rowRef}
      {...helpAttrs(layer.name, about, layer.clip ? "`Alt`-click releases the clip · Right-click opens the layer menu" : "`Alt`-click clips to the layer below · Right-click opens the layer menu")}
      onClick={(e) => {
        // Alt-click: clip this layer to the one below (a clipping mask), or release it
        if (e.altKey && (!lowest || layer.clip)) sendCmd({ op: "set_layer", id: layer.id, props: { clip: !layer.clip } });
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        if (!selected) afterTransform(() => select(layer.id));
        setMenu({ x: e.clientX, y: e.clientY });
      }}
      onPointerDown={(e) => {
        // Shift-click selects a run of layers, Ctrl-click adds or removes one; what is then changed applies to all of them.
        // (Ctrl-click on the picture or folder selects its pixels: see pickPixels)
        if (e.button !== 0 || renaming) return;
        const mode = e.shiftKey ? "range" : e.ctrlKey || e.metaKey ? "toggle" : "only";
        const alone = mode === "only" && useApp.getState().selectedIds.length > 1 && selected; // pressed among several: they are dragged together
        if (!alone) afterTransform(() => select(layer.id, mode));
        else if (!main) useApp.getState().setMain(layer.id);
        pressRow(e, layer.id, alone, e.currentTarget.parentElement!);
      }}
    >
      <SweepButton kind="visible" on={layer.visible} apply={setProp("visible")} title={layer.visible ? "Hide" : "Show"} help={group ? "Shows or hides the group." : "Shows or hides the layer."}>
        <EyeIcon off={!layer.visible} />
      </SweepButton>
      <SweepButton
        kind="solo"
        on={soloed}
        className="icon-button solo-dot"
        apply={(value) => {
          const { solo, setSolo } = useApp.getState();
          if (solo.includes(layer.id) !== value) setSolo(toggleSolo(solo, layer.id));
        }}
        title="Solo"
        help={soloed ? "Soloed: only soloed layers show." : "Shows only the soloed layers."}
        keys={`${SWEEP_KEYS} · \`Esc\` ends every solo`}
      >
        <span className="dot" />
      </SweepButton>
      <SweepButton
        kind="target"
        on={layer.target}
        apply={setProp("target")}
        title="Target"
        help={layer.target ? "A training target: not in the picture; other layers train toward it." : group ? "Makes the group a training target: its layers leave the picture." : "Makes this a training target: it leaves the picture; other layers train toward it."}
      >
        <TargetIcon />
      </SweepButton>
      {around.length > 0 && <span className="layer-indent" style={{ "--depth": around.length } as CSSProperties} />}
      {layer.clip && !lowest && (
        <span className="clip-mark">
          <ClipIcon size={12} />
        </span>
      )}
      {group ? (
        <>
          <button
            type="button"
            className="group-fold"
            aria-label="Fold"
            aria-expanded={!group.folded}
            {...helpAttrs("Fold", "Shows or hides the group's layers in this list.", "Click · `Alt`-click folds the groups inside too")}
            onPointerDown={(e) => e.stopPropagation()} // the selection stays where it is
            onClick={(e) => {
              e.stopPropagation();
              fold(e.altKey);
            }}
          >
            <FoldIcon />
          </button>
          <span className="group-folder" {...pickPixels(layer.id, "layer")} {...helpAttrs(layer.name, `Group${layer.target ? ", training target" : ""}.`, SELECT_KEYS)}>
            <FolderIcon size={20} />
          </span>
        </>
      ) : layer.kind === "text" ? <TextThumb layer={layer} attrs={pickPixels(layer.id, "layer")} /> : <Thumb
        layer={layer}
        attrs={{ ...pickPixels(layer.id, "layer"), ...helpAttrs(layer.name, `${KIND_LABEL[kind]} layer${layer.target ? ", training target" : ""}.`, SELECT_KEYS) }}
        painting={paintingOn === "layer"}
        onPick={() => {
          if (brushOn !== "layer") setBrush({ on: "layer", erase: false });
        }}
      />}
      <div className="layer-text">
        {renaming ? (
          <input
            className="text layer-rename"
            autoFocus
            defaultValue={layer.name}
            onFocus={(e) => e.target.select()}
            onKeyDown={(e) => {
              if (e.key === "Enter") (e.target as HTMLInputElement).blur();
              if (e.key === "Escape") setRenaming(false);
              e.stopPropagation();
            }}
            onBlur={(e) => {
              const name = e.target.value.trim();
              if (renaming && name && name !== layer.name) sendCmd({ op: "set_layer", id: layer.id, props: { name } });
              setRenaming(false);
            }}
          />
        ) : (
          <span className="layer-name" onDoubleClick={() => setRenaming(true)} {...helpAttrs("Name", "The layer's name.", "Double-click renames")}>
            {layer.name}
          </span>
        )}
        <span className="layer-meta">
          <span className="layer-kind" data-kind={kind}>
            {KIND_LABEL[kind]}
          </span>
          {layer.target && <span className="layer-kind layer-target-tag">Target</span>}
          {training && (
            <span className="layer-training" data-state={training}>
              {training === "running" ? "Training" : "Paused"}
            </span>
          )}
          {" "}
          {pretty(shownBlend(layers, layer))}, {Math.round(layer.opacity * 100)}%
        </span>
      </div>
      {layer.effects.length > 0 && (
        <button
          type="button"
          className="icon-button fx-button"
          data-off={!layer.effects_on || undefined}
          aria-pressed={layer.effects_on}
          aria-label="Layer effects"
          onPointerDown={(e) => e.stopPropagation()}
          {...fxMarkerProps(layer, sendCmd)}
        >
          <Icon name="fx" />
        </button>
      )}
      {layer.mask && (
        <button
          type="button"
          className="icon-button mask-button"
          data-active={maskShown || undefined}
          data-painting={paintingOn === "mask" || undefined}
          title="Mask"
          {...helpAttrs("Mask", group ? "The group's mask." : "The layer's mask.", "Click paints on it · `Alt`-click shows the mask itself · `Ctrl`-click selects it")}
          aria-label="Layer mask"
          {...pickPixels(layer.id, "mask")}
          onClick={(e) => {
            e.stopPropagation();
            if (e.altKey) return setMaskView(maskShown ? null : layer.id);
            chooseTool("brush", () => setBrush({ on: "mask", erase: true }));
          }}
        >
          <img className="mask-thumb" alt="" draggable={false} src={`/api/layers/${layer.id}/mask?size=64&v=${maskKey}${layer.mask.invert ? "i" : ""}`} />
        </button>
      )}
      {menu && <RowMenu layer={layer} at={menu} onClose={() => setMenu(null)} />}
    </li>
  );
}

/** Selects the layer that is training and opens its Train tab; its help names the layer. */
function GoToTraining() {
  const name = useApp((s) => s.doc?.layers.find((l) => l.id === s.training?.layer)?.name ?? "the training layer");
  const showTraining = useApp((s) => s.showTraining);
  return (
    <IconButton title={`Go to ${name}`} help={`Selects ${name}, the training layer, and opens its Train tab.`} onClick={showTraining}>
      <GoToIcon />
    </IconButton>
  );
}

/** While rows are dragged: the line where they land, and their name at the pointer. */
function DropMarks({ list }: { list: RefObject<HTMLUListElement> }) {
  const drag = useRowDrag((s) => s.drag);
  const line = useRef<HTMLDivElement>(null);
  const mark = drag?.land?.line;
  useLayoutEffect(() => {
    const row = mark && list.current?.querySelector<HTMLElement>(`[data-id="${CSS.escape(mark.row)}"]`);
    if (!row || !line.current) return;
    line.current.style.top = `${row.offsetTop + (mark.side === "top" ? 0 : row.offsetHeight) - 1}px`;
  });
  if (!drag) return null;
  return (
    <>
      {mark && <div ref={line} className="drop-line" style={{ "--depth": mark.depth } as CSSProperties} />}
      {createPortal(
        <div className="drag-tag" style={{ left: drag.x + 14, top: drag.y + 10 }}>
          {drag.tag}
        </div>,
        document.body,
      )}
    </>
  );
}

export function LayersPanel() {
  const doc = useApp((s) => s.doc);
  const training = useApp((s) => liveRun(s.training));
  const selectedId = useApp((s) => s.selectedId);
  const sendCmd = useApp((s) => s.sendCmd);
  const blendModes = useApp((s) => s.blendModes);
  const targetView = useApp((s) => s.targetView);
  const setTargetView = useApp((s) => s.setTargetView);
  const transforming = useApp((s) => s.transforming);
  const gesture = useRef("");
  const list = useRef<HTMLUListElement | null>(null);
  const listRef = useCallback((ul: HTMLUListElement | null) => {
    list.current = ul;
    ctrlOver(ul);
  }, []);
  // a layer selected elsewhere (on the canvas, by an undo) is kept in sight: the groups it is in unfold
  useEffect(() => {
    const layers = useApp.getState().doc?.layers ?? [];
    if (!selectedId) return;
    for (const id of groupsAround(layers, selectedId)) if (layers.some((l) => l.id === id && isGroup(l) && l.folded)) sendCmd({ op: "fold_group", id, folded: false });
  }, [selectedId]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!doc) return null;
  const selected = doc.layers.find((l) => l.id === selectedId) ?? null;

  /** One layer per chosen image, together one undo step. */
  const addImages = async () => {
    const step = newGestureId();
    for (const asset of await chooseImages()) sendCmd({ op: "add_image", asset: asset.id }, step);
  };

  return (
    <div className="layers">
      <header className="panel-head">
        <h2>Layers</h2>
        <div className="panel-actions">
          {training && <GoToTraining />}
          {training && (
            <button type="button" className="button stop-training" onClick={() => send({ type: "train", action: "stop" })} {...helpAttrs("Stop training", "Stops every run. Layers keep what they learned and can carry on later.")}>
              <StopIcon /> Stop training
            </button>
          )}
          <IconButton title="+ CPPN layer" onClick={() => sendCmd({ op: "add_cppn" })}>
            <PlusIcon />
          </IconButton>
          <IconButton title="+ Image" help="Adds image layers; files dropped on the window too." onClick={() => void addImages()}>
            <ImageIcon />
          </IconButton>
          <IconButton
            title="+ Pixels"
            help="An empty pixel layer, to paint and fill."
            onClick={() =>
              chooseTool("brush", () => {
                sendCmd({ op: "add_pixels", above: selected?.id });
                useApp.getState().setBrush({ on: "layer", erase: false });
              })
            }
          >
            <BrushIcon />
          </IconButton>
          <IconButton title="+ Group" help="Groups the selected layers." keys="`Ctrl+G`" disabled={transforming} onClick={groupSelected}>
            <FolderIcon />
          </IconButton>
          <IconButton title="Duplicate" help="Duplicates the selected layers in place." keys="`Ctrl+J`" disabled={!selected || transforming} onClick={duplicateSelected}>
            <CopyIcon />
          </IconButton>
          <IconButton title="Delete" help={isGroup(selected) ? "Deletes the selected group and all it holds." : "Deletes the selected layer."} keys="`Delete`" disabled={!selected || transforming} onClick={() => selected && sendCmd({ op: "remove_layer", id: selected.id })}>
            <TrashIcon />
          </IconButton>
        </div>
      </header>

      {doc.layers.some((l) => l.target) && (
        <div className="target-view" {...helpAttrs("Show", "Artwork: the exported layers. Targets: what CPPN layers train toward; never exported.")}>
          <Segmented
            label="Show"
            value={targetView}
            options={[
              { value: "picture", label: "Artwork", icon: <BrushIcon /> },
              { value: "both", label: "Both", icon: <Icon name="both" size={16} /> },
              { value: "target", label: "Targets", icon: <TargetIcon /> },
            ]}
            onChange={setTargetView}
          />
        </div>
      )}

      {selected && (
        <div className="blend-bar">
          <span className="blend-mode" {...blendProps(selected, sendCmd, isGroup(selected) && mustIsolate(doc.layers, selected))}>
            <BlendPicker
              key={selected.id}
              value={shownBlend(doc.layers, selected)}
              modes={blendModes.length ? blendModes : [selected.blend]}
              passThrough={isGroup(selected) ? !mustIsolate(doc.layers, selected) : undefined}
              onChange={(blend) => sendCmd({ op: "set_layer", id: selected.id, props: { blend } })}
            />
          </span>
          <label className="opacity" {...opacityProps(selected, sendCmd)}>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={selected.opacity}
              aria-label="Opacity"
              onPointerDown={() => {
                gesture.current = newGestureId();
              }}
              onKeyDown={() => {
                gesture.current = newGestureId(); // each arrow key is its own step, not part of the last drag
              }}
              onChange={(e) => sendCmd({ op: "set_layer", id: selected.id, props: { opacity: Number(e.target.value) } }, gesture.current)}
            />
            <span className="opacity-value">{Math.round(selected.opacity * 100)}%</span>
          </label>
        </div>
      )}

      {doc.layers.length === 0 ? (
        <p className="empty">No layers yet. Add a CPPN layer to start.</p>
      ) : (
        <ul className="layer-list" ref={listRef}>
          {[...unfolded(doc.layers)].reverse().map((layer) => (
            <Row key={layer.id} layer={layer} layers={doc.layers} />
          ))}
          <DropMarks list={list} />
        </ul>
      )}
    </div>
  );
}
