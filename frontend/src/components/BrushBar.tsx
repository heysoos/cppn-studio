// The brush's and the eraser's settings, along the top of the canvas while either is the tool.
// On a layer's pixels: the paint bar (tips, size, hardness, opacity, flow; the rest of the
// tip folded away). On a mask: the mask bar (hide or reveal, a few tips, size, hardness, opacity, and
// how the mask is shown). A live layer (CPPN, an imported image) has no pixels until it is
// rasterized: the bar offers that instead.
import { useEffect, useRef, type ReactNode } from "react";
import type { Layer } from "../protocol";
import { rasterize } from "../actions";
import { brushTarget } from "../layers/kinds";
import { DEFAULT_BRUSH, forMask, MASK_TIPS, pickTip, SIZE_RANGE, type Brush } from "../state/brush";
import { paints, selectedLayer, useApp } from "../state/store";
import { clickKeys, helpAttrs } from "../kit/help";
import { useFold } from "../kit/fold";
import { stampCoverage, TIP_LABELS, TIP_NAMES, TIP_PRESETS, type TipName } from "../render/tips";
import { Icon } from "../effects/icons";
import { Segmented, Slider } from "./controls";

const TIP_HELP: Record<TipName, string> = {
  hard: "A round tip with a crisp edge.",
  soft: "A round tip that fades out to its edge.",
  airbrush: "A soft tip with low flow: paint builds up as you go over it.",
  flat: "A flat tip: thin one way, wide the other.",
  calligraphy: "A thin slanted nib: strokes swell and thin with their direction.",
  chalk: "A grainy tip, like chalk on rough paper.",
  spatter: "Scattered droplets.",
};

/** Read a theme colour as numbers, to draw the tips' pictures with. */
function themeInk(name: string): [number, number, number] {
  const probe = document.createElement("span");
  probe.style.color = `var(${name})`;
  document.body.appendChild(probe);
  const rgb = getComputedStyle(probe).color.match(/[\d.]+/g)!.slice(0, 3).map(Number);
  probe.remove();
  return rgb as [number, number, number];
}

const TILE_W = 40;
const TILE_H = 22;
// a short wave, the same in every tile
const TILE_STROKE: [number, number][] = Array.from({ length: 13 }, (_, i) => [6 + i * 2.33, 11 - 5 * Math.sin((i / 12) * Math.PI * 2)]);

/** A tip's picture: a short stroke of it. */
function TipPicture({ name }: { name: TipName }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useApp((s) => s.theme);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const { tip, flow } = TIP_PRESETS[name];
    // a little denser than the brush, so the airbrush shows at this size
    const cover = stampCoverage(TILE_W, TILE_H, TILE_STROKE, 3.2, tip, name === "airbrush" ? 0.25 : flow, 7);
    const [r, g, b] = themeInk("--c-ink");
    const image = new ImageData(TILE_W, TILE_H);
    cover.forEach((c, i) => {
      image.data.set([r, g, b, Math.round(c * 255)], i * 4);
    });
    canvas.getContext("2d")!.putImageData(image, 0, 0);
  }, [name, theme]);
  return <canvas ref={ref} width={TILE_W} height={TILE_H} aria-hidden="true" />;
}

export function TipTiles({ names, brush, setBrush }: { names: TipName[]; brush: Brush; setBrush: (patch: Partial<Brush>) => void }) {
  return (
    <div
      className="tip-tiles"
      role="radiogroup"
      aria-label="Tip"
      onContextMenu={(e) => {
        e.preventDefault();
        setBrush(pickTip(DEFAULT_BRUSH.tipName));
      }}
    >
      {names.map((name) => (
        <button
          key={name}
          type="button"
          role="radio"
          className="tip-tile"
          aria-checked={brush.tipName === name}
          aria-label={TIP_LABELS[name]}
          onClick={() => setBrush(pickTip(name))}
          {...helpAttrs(TIP_LABELS[name], TIP_HELP[name], clickKeys({ reset: true }))}
        >
          <TipPicture name={name} />
        </button>
      ))}
    </div>
  );
}

/** Whether the tool works on the layer's own pixels or on its mask. */
export function PixelsOrMask({ brush, setBrush }: { brush: Brush; setBrush: (patch: Partial<Brush>) => void }) {
  return (
    <Segmented
      value={brush.on}
      options={[
        { value: "layer", label: "Pixels" },
        { value: "mask", label: "Mask" },
      ]}
      onChange={(next) => setBrush({ on: next, erase: next === "mask" })}
    />
  );
}

/** A live layer has no pixels until it is rasterized: the bar offers that, or a layer above. */
export function LockedBar({ layer, pick }: { layer: Layer; pick: ReactNode }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const setBrush = useApp((s) => s.setBrush);
  return (
    <div className="brush-bar">
      {pick}
      <span className="brush-what">{layer.name} is live: its pixels come from its settings.</span>
      <button type="button" className="button" onClick={() => rasterize(layer.id)} {...helpAttrs("Rasterize", "Turns this layer into a pixel layer, looking the same. Its settings go; undo brings them back.")}>
        Rasterize
      </button>
      <button
        type="button"
        className="button"
        onClick={() => {
          sendCmd({ op: "add_pixels", above: layer.id });
          setBrush({ on: "layer", erase: false });
        }}
        {...helpAttrs("+ Layer above", "Paints on a new pixel layer above this one, which stays as it is.")}
      >
        + Layer above
      </button>
    </div>
  );
}

/** On a live layer the brush and fill still work: their pixels go on a new layer above it. */
export function AboveTag({ layer }: { layer: Layer }) {
  return (
    <span className="brush-what" {...helpAttrs("New layer above", `${layer.name} is live, so the first stroke or fill goes on a new pixel layer above it, which stays selected.`)}>
      → new layer
    </span>
  );
}

/** The meters every brush has. `strength`: the opacity's help. */
export function brushMeters(brush: Brush, setBrush: (patch: Partial<Brush>) => void, heightPx: number, strength = "The most a stroke covers, however often it goes over a place.") {
  const size = <Slider icon={<Icon name="sizeup" size={12} />} label="Size" value={brush.size} min={SIZE_RANGE[0]} max={SIZE_RANGE[1]} log displayScale={heightPx / 2} digits={0} suffix=" px" resetTo={DEFAULT_BRUSH.size} help="The brush's width in canvas pixels; it keeps its share of the canvas if the canvas is resized." onChange={(v) => setBrush({ size: v })} />;
  const hardness = <Slider icon={<Icon name="hardness" size={12} />} label="Hardness" value={brush.hardness} min={0} max={1} displayScale={100} digits={0} suffix="%" resetTo={TIP_PRESETS[brush.tipName].tip.hardness} help="How much of the tip is solid before it fades to its edge." onChange={(v) => setBrush({ hardness: v })} />;
  const opacity = <Slider icon={<Icon name="opacity" size={12} />} label="Opacity" value={brush.opacity} min={0.01} max={1} displayScale={100} digits={0} suffix="%" resetTo={1} help={strength} onChange={(v) => setBrush({ opacity: v })} />;
  return { size, hardness, opacity };
}

export function BrushBar() {
  const tool = useApp((s) => s.tool);
  const brush = useApp((s) => s.brush);
  const setBrush = useApp((s) => s.setBrush);
  const layer = useApp(selectedLayer);
  const quick = useApp((s) => !!s.quick); // it has a bar of its own
  const maskView = useApp((s) => s.maskView);
  const setMaskView = useApp((s) => s.setMaskView);
  const overlay = useApp((s) => s.maskOverlay);
  const setOverlay = useApp((s) => s.setMaskOverlay);
  const [more, toggleMore] = useFold("Brush tip", true);
  const heightPx = useApp((s) => s.doc?.canvas.height_px ?? 1000);
  // a mask offers only the mask tips: one left over from painting pixels gives way to the hard round
  const onMaskNow = !quick && !!layer && paints(tool) && brushTarget(layer, brush.on) === "mask";
  useEffect(() => {
    const patch = onMaskNow ? forMask(brush) : null;
    if (patch) setBrush(patch);
  }, [onMaskNow, brush.tipName]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!paints(tool) || quick) return null;
  if (!layer) {
    return (
      <div className="brush-bar">
        <span className="brush-what">Select a layer to paint on.</span>
      </div>
    );
  }
  const target = brushTarget(layer, brush.on);
  const on = target === "mask" ? "mask" : "layer";
  const pick = <PixelsOrMask brush={brush} setBrush={setBrush} />;
  if (target === "locked" && tool === "eraser") return <LockedBar layer={layer} pick={pick} />;
  const { size, hardness, opacity } = brushMeters(brush, setBrush, heightPx);

  if (on === "mask") {
    return (
      <div className="brush-bar">
        {pick}
        {layer.mask?.layer && (
          <span className="brush-what" {...helpAttrs("Live mask", "This mask is read from a layer. The first stroke turns it into pixels, as it looks now; undo brings the link back.")}>
            Live mask: a stroke makes it pixels.
          </span>
        )}
        {tool === "brush" ? (
          <Segmented
            value={brush.erase ? "erase" : "paint"}
            options={[
              { value: "erase", label: "Hide", icon: <Icon name="eyeoff" size={13} /> },
              { value: "paint", label: "Reveal", icon: <Icon name="eye" size={13} /> },
            ]}
            onChange={(mode) => setBrush({ erase: mode === "erase" })}
            help="Hide paints the layer away; Reveal brings it back."
          />
        ) : (
          <span className="brush-what">The eraser hides.</span>
        )}
        <TipTiles names={MASK_TIPS} brush={brush} setBrush={setBrush} />
        {size}
        {hardness}
        {opacity}
        <span {...helpAttrs("View", "Overlay washes the hidden parts in red; Result shows the picture; Mask shows the mask alone, white showing.")}>
          <Segmented
            value={maskView === layer.id ? "mask" : overlay ? "overlay" : "result"}
            options={[
              { value: "overlay", label: "Overlay", icon: <Icon name="viewoverlay" size={13} /> },
              { value: "result", label: "Result", icon: <Icon name="viewresult" size={13} /> },
              { value: "mask", label: "Mask only", icon: <Icon name="viewmask" size={13} /> },
            ]}
            onChange={(look) => {
              setMaskView(look === "mask" ? layer.id : null);
              if (look !== "mask") setOverlay(look === "overlay");
            }}
          />
        </span>
      </div>
    );
  }

  const preset = TIP_PRESETS[brush.tipName];
  return (
    <div className="brush-bar">
      {pick}
      {target === "locked" && <AboveTag layer={layer} />}
      <TipTiles names={TIP_NAMES} brush={brush} setBrush={setBrush} />
      {tool === "eraser" && <span className="brush-what">Eraser</span>}
      {size}
      {hardness}
      {opacity}
      <Slider icon={<Icon name="flow" size={12} />} label="Flow" value={brush.flow} min={0.01} max={1} displayScale={100} digits={0} suffix="%" resetTo={preset.flow} help="How much each dab adds: low flow builds up where the brush goes over again." onChange={(v) => setBrush({ flow: v })} />
      <button type="button" className="brush-more" aria-expanded={more} onClick={toggleMore} {...helpAttrs("Tip", "Spacing, angle, roundness and scatter of the tip.")}>
        Tip {more ? "▴" : "▾"}
      </button>
      {more && (
        <div className="brush-more-row">
          <Slider label="Spacing" value={brush.spacing} min={0.01} max={2} log displayScale={100} digits={0} suffix="%" resetTo={preset.tip.spacing} help="The gap between dabs, as a share of the brush's width." onChange={(v) => setBrush({ spacing: v })} />
          <Slider label="Angle" value={brush.angle} min={-90} max={90} digits={0} suffix="°" resetTo={preset.tip.angle} help="Which way a flat or narrow tip points." onChange={(v) => setBrush({ angle: v })} />
          <Slider label="Roundness" value={brush.roundness} min={0.05} max={1} displayScale={100} digits={0} suffix="%" resetTo={preset.tip.roundness} help="How wide the tip is across, as a share of its length." onChange={(v) => setBrush({ roundness: v })} />
          <Slider label="Scatter" value={brush.scatter} min={0} max={2} displayScale={100} digits={0} suffix="%" resetTo={preset.tip.scatter} help="How far dabs land from the line, as a share of the brush's width." onChange={(v) => setBrush({ scatter: v })} />
        </div>
      )}
    </div>
  );
}
