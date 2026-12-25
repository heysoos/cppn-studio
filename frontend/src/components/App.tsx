// The window: top bar, tools, canvas, layers and properties, the help bar under the canvas, status line.
import { useEffect } from "react";
import { afterTransform, transformCanvas, chooseTool, useUi } from "../actions";
import { onCopy, onPaste } from "../input/clipboard";
import { CanvasBoxBar } from "../canvasBox/CanvasBoxBar";
import { useCanvasBox } from "../canvasBox/state";
import { dropPointerFocus } from "../input/focus";
import { onShortcut } from "../input/shortcuts";
import { uploadAsset } from "../net/socket";
import { newGestureId, selectedLayer, useApp, type EngineStatus, type PanelTab } from "../state/store";
import type { Layer } from "../protocol";
import { CanvasView } from "./CanvasView";
import { CompactMeters, IconButton } from "./controls";
import { CanvasSizeDialog, ConfirmDialog, ExportDialog, NewDocDialog, RecoveryDialog } from "./Dialogs";
import { BrushBar } from "./BrushBar";
import { ColourSwatches } from "./ColourSwatches";
import { ColourWindow, GradientWindow } from "../palette/PaintPalette";
import { FillBar, MarqueeBar } from "./SelectBars";
import { QuickMaskBar, QuickMaskButton } from "./QuickMaskBar";
import { Guard } from "./Guard";
import { FitIcon } from "./icons";
import { TOOLS } from "./tools";
import { CharacterBar } from "../text/CharacterBar";
import { LayersPanel } from "./LayersPanel";
import { helpAttrs } from "../kit/help";
import { modeHelp } from "../modeHelp";
import { HelpBar, HoverScope } from "../kit/HoverScope";
import { LayerTab } from "./LayerTab";
import { NetworkTab } from "./NetworkTab";
import { HistoryWindow } from "./History";
import { TopBar } from "./TopBar";
import { Toast } from "./Toast";
import { TrainTab } from "./TrainTab";
import { WeightsDrawer } from "./WeightsDrawer";
import { AllEffectsHost } from "../effects/AllEffects";
import { EffectsTab, tabLabel } from "../effects/EffectsTab";
import { Icon } from "../effects/icons";

function Toolbar() {
  const tool = useApp((s) => s.tool);
  const requestFit = useApp((s) => s.requestFit);
  return (
    <nav className="toolbar" aria-label="Tools">
      {TOOLS.map((t) => (
        <IconButton key={t.tool} title={t.name} help={t.help} keys={t.keys} active={tool === t.tool} onClick={() => chooseTool(t.tool)}>
          {t.icon}
        </IconButton>
      ))}
      <span className="toolbar-gap" />
      <ColourSwatches />
      <QuickMaskButton />
      <IconButton title="Fit to window" help="Fits the whole canvas in the window." keys="`Ctrl+0`" onClick={requestFit}>
        <FitIcon />
      </IconButton>
    </nav>
  );
}

// The side panel can be made wider, and the split between the layer list and the settings below
// it moved; both are remembered. Double-click a divider to put it back.
// Named before the app became CPPN Studio; kept so saved choices carry over.
const LAYOUT_KEY = "cppn-maker.layout";
const MIN_PANEL = 320; // narrower than this the controls no longer fit
const LAYOUT_VARS = { width: "--panel-width", layers: "--layers-height" } as const;

function applyLayout(layout: Partial<Record<"width" | "layers", number>>): void {
  for (const kind of ["width", "layers"] as const) {
    if (layout[kind]) document.documentElement.style.setProperty(LAYOUT_VARS[kind], `${layout[kind]}px`);
    else document.documentElement.style.removeProperty(LAYOUT_VARS[kind]);
  }
}
function readLayout(): Partial<Record<"width" | "layers", number>> {
  try {
    return JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "{}");
  } catch {
    return {};
  }
}
if (typeof document !== "undefined") applyLayout(readLayout());

function Splitter({ kind }: { kind: "width" | "layers" }) {
  const save = (value: number | undefined) => {
    const layout = { ...readLayout(), [kind]: value };
    localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout));
    applyLayout(layout);
  };
  return (
    <div
      className={`splitter splitter-${kind}`}
      role="separator"
      aria-orientation={kind === "width" ? "vertical" : "horizontal"}
      title="Resize"
      {...helpAttrs("Resize", kind === "width" ? "The side panel's width; remembered." : "Layers list height; remembered.", "Drag resizes · Double-click resets")}
      onDoubleClick={() => save(undefined)}
      onPointerDown={(e) => {
        e.preventDefault();
        const handle = e.currentTarget;
        const side = handle.closest(".side")!.getBoundingClientRect();
        handle.setPointerCapture(e.pointerId);
        const move = (ev: PointerEvent) => {
          if (kind === "width") save(Math.round(Math.min(Math.max(window.innerWidth - ev.clientX, MIN_PANEL), Math.max(MIN_PANEL, window.innerWidth - 360))));
          else save(Math.round(Math.min(Math.max(ev.clientY - side.top, 90), side.height - 180)));
        };
        const up = () => {
          handle.removeEventListener("pointermove", move);
          handle.removeEventListener("pointerup", up);
        };
        handle.addEventListener("pointermove", move);
        handle.addEventListener("pointerup", up);
      }}
    />
  );
}

/** The help bar under the canvas: during a transform, its keys show while nothing is pointed at. */
function CanvasHelp() {
  const transforming = useApp((s) => s.transforming);
  return <HelpBar idle={useCanvasBox((box) => modeHelp(transforming, box))} />;
}

/** The tabs over the layer's settings, each with its help. */
export function PanelTabs({ layer, shown, training, setTab }: { layer: Layer; shown: string; training: boolean; setTab: (tab: PanelTab) => void }) {
  const effects = layer.effects.length;
  return (
    <div className="tabs" role="tablist">
      {layer.kind === "cppn" && (
        <button type="button" role="tab" aria-selected={shown === "network"} {...helpAttrs("Network", "The layer's network: its inputs, layers, output and weights.")} onClick={() => setTab("network")}>
          <Icon name="network" />
          Network
        </button>
      )}
      {layer.kind === "cppn" && (
        <button type="button" role="tab" aria-selected={shown === "train"} {...helpAttrs("Train", "Trains the network towards target layers.")} onClick={() => setTab("train")}>
          <Icon name="train" />
          Train
          {training && <span className="dirty" title="Training" />}
        </button>
      )}
      <button type="button" role="tab" aria-selected={shown === "layer"} {...helpAttrs("Layer", "Name, mask, position and type of the layer.")} onClick={() => setTab("layer")}>
        <Icon name="layer" />
        Layer
      </button>
      <button type="button" role="tab" aria-selected={shown === "effects"} {...helpAttrs("Effects", "Effects applied to the layer, in order.")} aria-label={tabLabel(layer)} onClick={() => setTab("effects")}>
        <Icon name="fx" />
        Effects
        {effects > 0 && <span className="tab-count">{effects}</span>}
      </button>
    </div>
  );
}

function Properties() {
  const layer = useApp(selectedLayer);
  const tab = useApp((s) => s.panelTab);
  const setTab = useApp((s) => s.setPanelTab);
  const training = useApp((s) => s.training?.status === "running" && s.training.layer === s.selectedId);
  const count = useApp((s) => s.selectedIds.length);
  if (!layer) return <p className="empty">Select a layer to change it.</p>;
  // Network and Train are for CPPN layers only; every layer has Layer and Effects
  const shown = layer.kind === "cppn" || tab === "effects" ? tab : "layer";
  return (
    <div className="properties">
      <PanelTabs layer={layer} shown={shown} training={training} setTab={setTab} />
      {count > 1 && (
        <p className="multi-note" {...helpAttrs("Several layers", "Names, typed positions and latents stay per layer.", "`Shift`-click adds a run of layers · `Ctrl`-click adds or removes one")}>
          {count} layers selected · showing {layer.name} · edits apply to all
        </p>
      )}
      <HoverScope key={layer.id} bodyClass="tab-body">
        <Guard key={shown} name="This tab">
          {shown === "effects" ? (
            <EffectsTab layer={layer} />
          ) : layer.kind === "cppn" && shown === "network" ? (
            <NetworkTab layer={layer} />
          ) : layer.kind === "cppn" && shown === "train" ? (
            <TrainTab layer={layer} />
          ) : (
            <LayerTab layer={layer} />
          )}
        </Guard>
      </HoverScope>
    </div>
  );
}

function StatusBar() {
  const doc = useApp((s) => s.doc);
  const zoom = useApp((s) => s.viewport.zoom);
  const status = useApp((s) => s.status);
  const connected = useApp((s) => s.connected);
  useEffect(() => {
    let live = true;
    const poll = async () => {
      try {
        const response = await fetch("/api/status");
        if (live && response.ok) useApp.getState().setStatus((await response.json()) as EngineStatus);
      } catch {
        // the connection indicator already says the engine is unreachable
      }
    };
    void poll();
    const timer = window.setInterval(poll, 2000);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, []);
  if (!doc) return <footer className="statusbar" />;
  const c = doc.canvas;
  const percent = (zoom * 2 * window.devicePixelRatio) / c.height_px;
  const gb = (bytes: number) => (bytes / 2 ** 30).toFixed(1);
  return (
    <footer className="statusbar">
      <button type="button" className="status-link" onClick={(e) => (e.ctrlKey || e.metaKey ? transformCanvas() : afterTransform(() => useUi.getState().open("canvas")))} {...helpAttrs("Canvas size", "The canvas's size, in pixels and in print.", "Click edits · `Ctrl`-click transforms")}>
        <span>
          {c.width_px} × {c.height_px} px
        </span>
        <span>
          {(c.width_px / c.dpi).toFixed(1)} × {(c.height_px / c.dpi).toFixed(1)} in at {c.dpi} dpi
        </span>
      </button>
      <span>View {percent >= 0.1 ? Math.round(percent * 100) : (percent * 100).toFixed(1)}%</span>
      <span className="status-spacer" />
      {!connected && <span className="status-warn">Reconnecting to the engine…</span>}
      {status && (
        <>
          <span>{status.gpuName}</span>
          {status.vramTotal > 0 && (
            <span>
              {gb(status.vramUsed)} of {gb(status.vramTotal)} GB video memory
            </span>
          )}
          <span>Last render {Math.round(status.lastRenderMs)} ms</span>
          <span title="CPPN Studio version">v{status.version}</span>
        </>
      )}
    </footer>
  );
}

export function App() {
  const ready = useApp((s) => !!s.doc);
  const dialog = useUi((s) => s.dialog);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => onShortcut(event);
    window.addEventListener("keydown", onKey);
    window.addEventListener("copy", onCopy);
    window.addEventListener("cut", onCopy);
    window.addEventListener("paste", onPaste);
    const stopFocus = dropPointerFocus(window, document);
    return () => {
      stopFocus();
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("copy", onCopy);
      window.removeEventListener("cut", onCopy);
      window.removeEventListener("paste", onPaste);
    };
  }, []);
  // The engine stays authoritative for unsaved-changes prompts; this catches closing a browser tab.
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (useApp.getState().project.dirty) e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  // A file dropped on the window would otherwise replace the app with that file. Images become layers.
  useEffect(() => {
    const hasFiles = (e: DragEvent) => !!e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files");
    const over = (e: DragEvent) => {
      if (hasFiles(e)) e.preventDefault();
    };
    const drop = async (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      const { notify, sendCmd } = useApp.getState();
      const step = newGestureId(); // everything dropped at once is one undo step
      for (const file of Array.from(e.dataTransfer!.files)) {
        if (file.name.toLowerCase().endsWith(".cppn")) {
          notify("To open a project, use File, then Open.");
          continue;
        }
        try {
          sendCmd({ op: "add_image", asset: (await uploadAsset(file)).id }, step);
        } catch (error) {
          notify((error as Error).message, "error");
        }
      }
    };
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, []);

  const canvasBox = useCanvasBox((s) => !!s.rect);
  if (!ready) return <div className="app-loading">Starting the engine…</div>;
  return (
    <div className="app">
      <TopBar />
      <Toolbar />
      <main className="stage">
        <Guard name="The canvas">
          <CanvasView />
        </Guard>
        <CompactMeters.Provider value={true}>
          {canvasBox ? (
            <CanvasBoxBar />
          ) : (
            <>
              <BrushBar />
              <MarqueeBar />
              <FillBar />
              <QuickMaskBar />
              <CharacterBar />
            </>
          )}
        </CompactMeters.Provider>
        <Toast />
      </main>
      <WeightsDrawer />
      <aside className="side">
        <Splitter kind="width" />
        <HoverScope bodyClass="layers-scope">
          <Guard name="Layers">
            <LayersPanel />
          </Guard>
        </HoverScope>
        <Splitter kind="layers" />
        <Properties />
      </aside>
      <CanvasHelp />
      <StatusBar />
      {dialog === "new" && <NewDocDialog />}
      {dialog === "export" && <ExportDialog />}
      {dialog === "canvas" && <CanvasSizeDialog />}
      {dialog === "paint-fg" && <ColourWindow which="colour" onClose={() => useUi.getState().open(null)} />}
      {dialog === "paint-bg" && <ColourWindow which="background" onClose={() => useUi.getState().open(null)} />}
      {dialog === "paint-gradient" && <GradientWindow onClose={() => useUi.getState().open(null)} />}
      <HistoryWindow />
      <AllEffectsHost />
      <ConfirmDialog />
      <RecoveryDialog />
    </div>
  );
}
