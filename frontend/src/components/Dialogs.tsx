// New document, export, confirmation and crash-recovery dialogs.
import { useEffect, useState } from "react";
import { confirmKey, replaceDocument, transformCanvas, useUi } from "../actions";
import { pick, send } from "../net/socket";
import { KeyText } from "../kit/keyText";
import { ColourButton } from "../palette/ColourPicker";
import { useApp } from "../state/store";
import { Button, Dialog, NumberField, Segmented, Select, Toggle } from "./controls";

const SIZES: { label: string; inches?: [number, number]; pixels?: [number, number] }[] = [
  { label: "24 × 36 in poster", inches: [24, 36] },
  { label: "18 × 24 in", inches: [18, 24] },
  { label: "12 × 12 in square", inches: [12, 12] },
  { label: "A3 (11.7 × 16.5 in)", inches: [11.69, 16.54] },
  { label: "Screen, 3000 × 2000 px", pixels: [3000, 2000] },
];

// Common print-on-demand garment sizes; check the printer's own template before sending a file.
const PRINT_SIZES: typeof SIZES = [
  { label: "T-shirt print, 15 × 18 in (4500 × 5400 px at 300 dpi)", inches: [15, 18] },
  { label: "T-shirt print, 12 × 16 in (3600 × 4800 px at 300 dpi)", inches: [12, 16] },
  { label: "Square print, 12 × 12 in", inches: [12, 12] },
  ...SIZES,
];

/** Change the size, shape or resolution of the document that is open. */
export function CanvasSizeDialog() {
  const canvas = useApp((s) => s.doc)!.canvas;
  const sendCmd = useApp((s) => s.sendCmd);
  const close = () => useUi.getState().open(null);
  const [unit, setUnit] = useState<"in" | "px">("px");
  const [width, setWidth] = useState(canvas.width_px);
  const [height, setHeight] = useState(canvas.height_px);
  const [dpi, setDpi] = useState(canvas.dpi);
  const [layers, setLayers] = useState<"fit" | "keep">("fit");
  const px = (v: number) => Math.max(1, Math.round(unit === "in" ? v * dpi : v));
  const changed = px(width) !== canvas.width_px || px(height) !== canvas.height_px || dpi !== canvas.dpi;

  const apply = () => {
    sendCmd({ op: "set_canvas", props: { width_px: px(width), height_px: px(height), dpi }, layers });
    close();
  };

  return (
    <Dialog
      title="Canvas size"
      onClose={close}
      footer={
        <>
          <Button onClick={close}>Cancel</Button>
          <Button kind="primary" disabled={!changed} onClick={apply}>
            Apply
          </Button>
        </>
      }
    >
      <Select
        label="Size"
        value="custom"
        options={[{ value: "custom", label: "Choose a size…" }, ...PRINT_SIZES.map((s) => ({ value: s.label, label: s.label }))]}
        onChange={(label) => {
          const size = PRINT_SIZES.find((s) => s.label === label);
          if (!size) return;
          setUnit(size.inches ? "in" : "px");
          if (size.inches) setDpi(300);
          const [w, h] = size.inches ?? size.pixels!;
          setWidth(w);
          setHeight(h);
        }}
      />
      <div className="grid-2">
        <NumberField label="Width" value={width} digits={unit === "in" ? 2 : 0} suffix={` ${unit}`} onCommit={setWidth} />
        <NumberField label="Height" value={height} digits={unit === "in" ? 2 : 0} suffix={` ${unit}`} onCommit={setHeight} />
        <Select
          label="Units"
          value={unit}
          options={[
            { value: "px", label: "Pixels" },
            { value: "in", label: "Inches" },
          ]}
          onChange={(next) => {
            const k = next === "px" ? dpi : 1 / dpi;
            if (next !== unit) {
              setWidth(Number((width * k).toFixed(next === "px" ? 0 : 2)));
              setHeight(Number((height * k).toFixed(next === "px" ? 0 : 2)));
            }
            setUnit(next);
          }}
        />
        <NumberField label="Resolution" value={dpi} digits={0} suffix=" dpi" onCommit={(v) => setDpi(Math.max(1, v))} />
      </div>
      <div className="row">
        <Button
          onClick={() => {
            setWidth(height);
            setHeight(width);
          }}
          title="Swap width and height"
        >
          Turn it: {px(width) >= px(height) ? "make it tall" : "make it wide"}
        </Button>
        <Button
          onClick={() => {
            close();
            transformCanvas();
          }}
          help="Leaves this window and puts a box round the canvas, to drag it to size."
        >
          Transform canvas
        </Button>
      </div>
      <p className="caption">
        Now {canvas.width_px} × {canvas.height_px} px. It becomes {px(width)} × {px(height)} px, {(px(width) / dpi).toFixed(1)} × {(px(height) / dpi).toFixed(1)} in at {dpi} dpi.
      </p>
      <Segmented
        label="Layers"
        value={layers}
        options={[
          { value: "fit", label: "Scale to fit" },
          { value: "keep", label: "Keep their size" },
        ]}
        onChange={setLayers}
        help="Scale to fit keeps the arrangement whole; Keep their size keeps pixels and crops or adds room."
      />
    </Dialog>
  );
}

/** The background a new document starts with. */
const paper = () => getComputedStyle(document.documentElement).getPropertyValue("--c-paper").trim();

export function NewDocDialog() {
  const close = () => useUi.getState().open(null);
  const [unit, setUnit] = useState<"in" | "px">("in");
  const [width, setWidth] = useState(24);
  const [height, setHeight] = useState(36);
  const [dpi, setDpi] = useState(300);
  const [transparent, setTransparent] = useState(true);
  const [background, setBackground] = useState(paper);
  const px = (v: number) => Math.max(1, Math.round(unit === "in" ? v * dpi : v));

  const create = () => {
    close();
    void replaceDocument({ type: "new", width: px(width), height: px(height), dpi, background: transparent ? null : background });
  };

  return (
    <Dialog
      title="New document"
      onClose={close}
      footer={
        <>
          <Button onClick={close}>Cancel</Button>
          <Button kind="primary" onClick={create}>
            Create document
          </Button>
        </>
      }
    >
      <Select
        label="Size"
        value="custom"
        options={[{ value: "custom", label: "Choose a size…" }, ...SIZES.map((s) => ({ value: s.label, label: s.label }))]}
        onChange={(label) => {
          const size = SIZES.find((s) => s.label === label);
          if (!size) return;
          setUnit(size.inches ? "in" : "px");
          const [w, h] = size.inches ?? size.pixels!;
          setWidth(w);
          setHeight(h);
        }}
      />
      <div className="grid-2">
        <NumberField label="Width" value={width} digits={2} suffix={` ${unit}`} onCommit={setWidth} />
        <NumberField label="Height" value={height} digits={2} suffix={` ${unit}`} onCommit={setHeight} />
        <Select
          label="Units"
          value={unit}
          options={[
            { value: "in", label: "Inches" },
            { value: "px", label: "Pixels" },
          ]}
          onChange={(next) => {
            const k = next === "px" ? dpi : 1 / dpi;
            if (next !== unit) {
              setWidth(Number((width * k).toFixed(next === "px" ? 0 : 2)));
              setHeight(Number((height * k).toFixed(next === "px" ? 0 : 2)));
            }
            setUnit(next);
          }}
        />
        <NumberField label="Resolution" value={dpi} digits={0} suffix=" dpi" onCommit={(v) => setDpi(Math.max(1, v))} />
      </div>
      <p className="caption">
        {px(width)} × {px(height)} pixels
      </p>
      <Toggle label="Transparent background" checked={transparent} onChange={setTransparent} />
      {!transparent && (
        <div className="field">
          <span className="field-label">Background</span>
          <ColourButton name="Background" help="The colour behind every layer of the new document." value={background} resetTo={paper()} onChange={setBackground} live />
        </div>
      )}
    </Dialog>
  );
}

export function ExportDialog() {
  const doc = useApp((s) => s.doc)!;
  const project = useApp((s) => s.project);
  const exporting = useApp((s) => s.exporting);
  const [started, setStarted] = useState(false);
  const close = () => useUi.getState().open(null);
  const c = doc.canvas;
  const aspect = c.width_px / c.height_px;
  const [unit, setUnit] = useState<"in" | "px">("in");
  const [dpi, setDpi] = useState(c.dpi);
  const [widthPx, setWidthPx] = useState(c.width_px);
  const [format, setFormat] = useState<"tiff16" | "png8" | "bigtiff16">("tiff16");
  const [supersample, setSupersample] = useState<"1" | "2" | "4">("2");
  const [alpha, setAlpha] = useState(false);
  const [layers, setLayers] = useState(false);
  const heightPx = Math.max(1, Math.round(widthPx / aspect));
  const megabytes = (widthPx * heightPx * (alpha ? 4 : 3) * (format === "png8" ? 1 : 2)) / 2 ** 20;
  const show = (pixels: number) => (unit === "in" ? pixels / dpi : pixels);
  const fromShown = (v: number) => Math.max(1, Math.round(unit === "in" ? v * dpi : v));

  const start = async () => {
    const base = project.name.replace(/\.cppn$/, "") || "export";
    const path = await pick("export", `${base}${format === "png8" ? ".png" : ".tif"}`);
    if (!path) return;
    const layersDir = layers ? await pick("layers_dir") : null;
    if (layers && !layersDir) return;
    // "running" from this moment, not from the engine's first progress report, which can be seconds away
    useApp.getState().beginExport();
    setStarted(true);
    send({ type: "export", path, layersDir, options: { width: widthPx, height: heightPx, dpi, format, supersample: Number(supersample), alpha, tile: 1024 } });
  };

  // finished, failed or cancelled: the outcome is shown as a message in the main window
  useEffect(() => {
    if (started && !exporting) close();
  }, [started, exporting]);

  const busy = started || !!exporting;
  return (
    <Dialog
      title="Export"
      onClose={() => !busy && close()}
      footer={
        busy ? (
          <Button onClick={() => send({ type: "cancel_export" })}>Cancel export</Button>
        ) : (
          <>
            <Button onClick={close}>Close</Button>
            <Button kind="primary" onClick={start}>
              Export…
            </Button>
          </>
        )
      }
    >
      {busy ? (
        <div className="progress">
          <progress value={exporting?.done ?? 0} max={exporting?.total ?? 1} />
          <p className="caption">
            {exporting ? `${exporting.stage === "layers" ? "Layer files" : "Image"}: tile ${exporting.done} of ${exporting.total}` : "Starting…"}
          </p>
        </div>
      ) : (
        <>
          <div className="grid-2">
            <NumberField label="Width" value={show(widthPx)} digits={unit === "in" ? 2 : 0} suffix={` ${unit}`} onCommit={(v) => setWidthPx(fromShown(v))} />
            <NumberField label="Height" value={show(heightPx)} digits={unit === "in" ? 2 : 0} suffix={` ${unit}`} onCommit={(v) => setWidthPx(Math.max(1, Math.round(fromShown(v) * aspect)))} />
            <Select
              label="Units"
              value={unit}
              options={[
                { value: "in", label: "Inches" },
                { value: "px", label: "Pixels" },
              ]}
              onChange={setUnit}
            />
            <NumberField
              label="Resolution"
              value={dpi}
              digits={0}
              suffix=" dpi"
              onCommit={(v) => {
                const next = Math.max(1, v);
                if (unit === "in") setWidthPx(Math.max(1, Math.round((widthPx / dpi) * next)));
                setDpi(next);
              }}
            />
          </div>
          <p className="caption">
            {widthPx} × {heightPx} pixels, about {megabytes >= 1024 ? `${(megabytes / 1024).toFixed(1)} GB` : `${Math.round(megabytes)} MB`} before compression.
          </p>
          <Select
            label="Format"
            value={format}
            options={[
              { value: "tiff16", label: "TIFF, 16-bit (for print)" },
              { value: "png8", label: "PNG, 8-bit (for sharing)" },
              { value: "bigtiff16", label: "BigTIFF, 16-bit (over 4 GB; not for Photoshop)" },
            ]}
            onChange={setFormat}
          />
          <Select
            label="Smoothing"
            value={supersample}
            options={[
              { value: "1", label: "Off" },
              { value: "2", label: "2× (recommended)" },
              { value: "4", label: "4× (slow)" },
            ]}
            onChange={setSupersample}
          />
          <Toggle label="Keep transparency" checked={alpha} onChange={setAlpha} />
          <Toggle label="Also save each layer as its own file" checked={layers} onChange={setLayers} />
        </>
      )}
    </Dialog>
  );
}

export function ConfirmDialog() {
  const confirm = useUi((s) => s.confirm);
  return confirm ? <ConfirmBox confirm={confirm} /> : null;
}

/** A question: Cancel and the action itself named on its button, which Enter gives (unless
 * `enter: false`); Esc cancels. An `other` answer (Don't Apply) goes first. */
export function ConfirmBox({ confirm }: { confirm: NonNullable<ReturnType<typeof useUi.getState>["confirm"]> }) {
  useEffect(() => {
    // capture, and stopped here: the key answers the question and reaches no shortcut
    const onKey = (e: KeyboardEvent) => {
      const answer = confirmKey(e.key, confirm);
      if (answer === undefined) return;
      e.preventDefault();
      e.stopPropagation();
      confirm.resolve(answer);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [confirm]);
  return (
    <Dialog
      title={confirm.title}
      onClose={() => confirm.resolve(false)}
      footer={
        <>
          {confirm.other && <Button onClick={() => confirm.resolve("other")}>{confirm.other}</Button>}
          <Button onClick={() => confirm.resolve(false)}>Cancel</Button>
          <Button kind={confirm.other ? "primary" : "danger"} onClick={() => confirm.resolve(true)}>
            {confirm.ok}
          </Button>
        </>
      }
    >
      <p>
        <KeyText text={confirm.text} />
      </p>
    </Dialog>
  );
}

export function RecoveryDialog() {
  const recovery = useApp((s) => s.recovery);
  if (!recovery) return null;
  const when = new Date(recovery.savedAt).toLocaleString();
  return (
    <Dialog
      title="Restore unsaved work?"
      onClose={() => {}}
      footer={
        <>
          <Button onClick={() => send({ type: "recover", accept: false })}>Discard it</Button>
          <Button kind="primary" onClick={() => send({ type: "recover", accept: true })}>
            Restore
          </Button>
        </>
      }
    >
      <p>
        CPPN Studio closed with unsaved changes to {recovery.name}. A copy was kept from {when}.
      </p>
    </Dialog>
  );
}
