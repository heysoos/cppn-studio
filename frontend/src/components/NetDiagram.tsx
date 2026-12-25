// The network at a glance, and a place to change it: inputs, hidden layers (height = units),
// activations, output. Each part has the same data-link as its setting below, so hovering one
// lights up the other. Click a pill to edit that input, drag a layer to change its units, click
// a glyph or the output to step through the choices; right-click puts a part back. It is as wide
// as the section it sits in (scaled down when that is narrow), so the output and the count always show.
import { useLayoutEffect, useRef, useState } from "react";
import type { CPPNLayer, NetworkSpec } from "../protocol";
import { paramShort, paramTotal } from "../weights/draws";
import { useApp } from "../state/store";
import { helpAttrs } from "../kit/help";
import { activationHelp, activationPath, layerGlyph } from "../kit/glyphs";
import { netGeometry, OUT_X_FROM_RIGHT, PILL_W, type Bar } from "../kit/netGeometry";
import { addLayer, dragUnits, MOST_LAYERS, nextOutput } from "../kit/netEdit";
import { NETWORK } from "../settings/network";
import { InputThumb } from "./InputsEditor";
import { imagePills } from "../layers/imageInputs";

const W = 376; // the width before it is measured
const W_MIN = 340; // narrower than this the layers crowd: it is drawn this wide and scaled down to fit
const H = 196;

const OUT_CHANNELS = {
  rgb: [["R", "var(--c-chan-r)"], ["G", "var(--c-chan-g)"], ["B", "var(--c-chan-b)"]],
  oklab: [["L", "var(--c-ink-dim)"], ["a", "var(--c-series-4)"], ["b", "var(--c-series-2)"]],
  evenlab: [["L", "var(--c-ink-dim)"], ["a", "var(--c-series-4)"], ["b", "var(--c-series-2)"]],
  hsv: [["H", "var(--c-series-5)"], ["S", "var(--c-series-4)"], ["V", "var(--c-ink-dim)"]],
} as const;
const OUT_NAME = { rgb: "RGB", hsv: "HSV", oklab: "OKLab", evenlab: "Evenlab", mono: "Palette" } as const;
const ALPHA_CHANNEL = ["A", "url(#net-chk)"] as const;

function band(a: { top: number; h: number }, b: { top: number; h: number }, ax: number, bx: number, key: string) {
  const wires = [];
  const mx = (ax + bx) / 2;
  // the same level-in, level-out curve as the weights drawer's links
  const curve = (y0: number, y1: number) => `C ${mx} ${y0}, ${mx} ${y1}, ${bx} ${y1}`;
  for (let k = 0; k < 4; k++)
    for (let m = 0; m < 4; m += 2) {
      const [y0, y1] = [a.top + (a.h * (k + 0.5)) / 4, b.top + (b.h * (m + 0.5)) / 4];
      wires.push(<path key={`${key}-${k}-${m}`} className="net-wire net-wire-band" d={`M${ax} ${y0} ${curve(y0, y1)}`} />);
    }
  const back = `C ${mx} ${b.top + b.h}, ${mx} ${a.top + a.h}, ${ax} ${a.top + a.h}`;
  return (
    <g key={key}>
      <path className="net-band" d={`M${ax} ${a.top} ${curve(a.top, b.top)} L${bx} ${b.top + b.h} ${back} Z`} />
      {wires}
    </g>
  );
}

export type DiagramEdits = {
  onCycleAct: (i: number) => void;
  onWidths: (widths: number[]) => void;
  onOutput: (output: NetworkSpec["output"]) => void;
  /** A pill was clicked: open the setting with this link. */
  onPick: (link: string) => void;
};

/** The width of the element `ref` is on, kept up to date. */
function useWidth(fallback: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    const el = ref.current!;
    const measure = () => el.clientWidth > 0 && setWidth(el.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

export function NetDiagram({ layer, width, onCycleAct, onWidths, onOutput, onPick }: { layer: CPPNLayer; width?: number } & DiagramEdits) {
  const canvas = useApp((s) => s.doc!.canvas);
  const [box, measured] = useWidth(W);
  const fit = Math.floor(width ?? measured);
  const w = Math.max(W_MIN, fit); // the width it is laid out at
  const shown = Math.min(w, fit); // and drawn at
  const net = layer.net;
  const [drag, setDrag] = useState<{ index: number; y: number; start: number; units: number } | null>(null);
  const widths = drag ? net.widths.map((w, i) => (i === drag.index ? drag.units : w)) : net.widths;
  const g = netGeometry({ inputs: net.inputs, images: imagePills(net.image_inputs), zDim: net.z_dim, widths, width: w, height: H });
  const setUnits = (i: number, units: number) => units !== net.widths[i] && onWidths(net.widths.map((w, j) => (j === i ? units : w)));
  const first = g.layers[0];
  const last = g.layers[g.layers.length - 1];
  const ox = w - OUT_X_FROM_RIGHT;
  const colourChans = net.output === "mono" ? null : OUT_CHANNELS[net.output];
  const chans = colourChans && net.alpha ? [...colourChans, ALPHA_CHANNEL] : colourChans;
  const out = chans ? { top: g.mid - (chans.length * 22 - 4) / 2, h: chans.length * 22 - 4 } : { top: g.mid - 34, h: 68 };
  const zMax = Math.max(1, ...layer.z.map(Math.abs));

  return (
    <div ref={box} className="net-diagram-box">
    <svg className="net-diagram" width={shown} height={Math.round((H * shown) / w)} viewBox={`0 0 ${w} ${H}`}>
      <defs>
        <pattern id="net-chk" width="6" height="6" patternUnits="userSpaceOnUse">
          <rect width="6" height="6" style={{ fill: "var(--c-check-a)" }} />
          <rect width="3" height="3" style={{ fill: "var(--c-check-b)" }} />
          <rect x="3" y="3" width="3" height="3" style={{ fill: "var(--c-check-b)" }} />
        </pattern>
        <linearGradient id="net-mono" x1="0" y1="1" x2="0" y2="0">
          {net.gradient.map(([p, c], i) => (
            <stop key={i} offset={p} stopColor={c} />
          ))}
        </linearGradient>
      </defs>
      {g.pills.map((p, k) => {
        const yb = first.top + (first.h * (k + 0.5)) / g.pills.length;
        return <path key={p.key} className="net-wire" d={`M${PILL_W + 2} ${p.y} C ${PILL_W + 22} ${p.y}, ${PILL_W + 17} ${yb}, ${first.x - 9} ${yb}`} strokeDasharray={p.kind === "z" ? "2 2" : undefined} />;
      })}
      {g.layers.slice(1).map((b, i) => band(g.layers[i], b, g.layers[i].x + 9, b.x - 9, `b${i}`))}
      {band(last, out, last.x + 9, ox, "out")}
      <g
        className="net-out"
        data-link="out"
        role="button"
        onClick={() => onOutput(nextOutput(net.output))}
        onContextMenu={(e) => {
          e.preventDefault();
          if (net.output !== NETWORK.output.default) onOutput(NETWORK.output.default);
        }}
        {...helpAttrs("Output", `${OUT_NAME[net.output]}: what the last layer's values become.`, "Click for the next kind · Right-click goes back to RGB · ⟲ starts the network again")}
      >
        {chans ? (
          chans.map(([l, c], k) => (
            <g key={l}>
              <rect x={ox} y={out.top + k * 22} width="18" height="18" rx="3" style={{ fill: c }} />
              <text className="net-out-letter" x={ox + 9} y={out.top + k * 22 + 12.5} textAnchor="middle">
                {l}
              </text>
            </g>
          ))
        ) : (
          <rect x={ox} y={out.top} width="18" height={out.h} rx="3" fill="url(#net-mono)" />
        )}
        <rect x={ox - 4} y={g.mid - 52} width="28" height="104" fill="transparent" />
        <text x={ox + 9} y={g.mid + 62} textAnchor="middle">
          {OUT_NAME[net.output]}
        </text>
        {net.alpha && (
          <text x={ox + 9} y={g.mid + 74} textAnchor="middle">
            + alpha
          </text>
        )}
      </g>
      {g.pills.map((p) => {
        const help =
          p.kind === "z"
            ? helpAttrs("Latent", "Extra values fed to every pixel; changing them morphs the picture, keeping its character.", "Click edits")
            : p.kind === "image"
              ? helpAttrs("Image input", "A picture fed in: its brightness, or one of its channels.", "Click edits")
              : helpAttrs("Input", "A formula over x, y and r, fed to the network as one input.", "Click edits the formula");
        const label = p.kind === "z" ? `latent ×${net.z_dim}` : p.kind === "image" ? `image ${p.index + 1}${p.tag && ` ${p.tag}`}` : net.inputs[p.index];
        const image = p.kind === "image" ? net.image_inputs[p.index] : undefined;
        return (
          <g key={p.key} className="net-pill" data-kind={p.kind} data-link={p.link} role="button" onClick={() => onPick(p.link)} {...help}>
            <rect className="net-pill-bg" x="2" y={p.y - 10} width={PILL_W} height="20" rx="3" />
            {p.kind === "input" && (
              <foreignObject x="4" y={p.y - 8} width="24" height="16">
                <InputThumb source={net.inputs[p.index]} aspect={canvas.width_px / canvas.height_px} scale={net.coord_scale} normalize={net.normalize_inputs} size={16} />
              </foreignObject>
            )}
            {p.kind === "image" && (
              <>
                <rect x="4" y={p.y - 8} width="24" height="16" rx="2" className="net-image" />
                {image && !image.layer && (
                  <image className="net-image-pic" data-tag={p.tag || undefined} href={`/api/assets/${image.asset}/thumb?size=48`} x="4" y={p.y - 8} width="24" height="16" preserveAspectRatio="xMidYMid slice" />
                )}
              </>
            )}
            {p.kind === "z" &&
              layer.z.slice(0, 8).map((v, k) => <rect key={k} x={4 + k * 3} y={p.y - Math.max(0, v / zMax) * 7} width="2" height={Math.max(1, (Math.abs(v) / zMax) * 7)} className="net-zbar" />)}
            <text x="32" y={p.y + 3.5}>
              {label.length > 11 ? `${label.slice(0, 10)}…` : label}
            </text>
          </g>
        );
      })}
      {g.layers.map((b: Bar) => (
        <g key={b.link}>
          <g
            className="net-layer"
            data-link={b.link}
            data-link-also={`act:${b.index}`}
            data-dragging={drag?.index === b.index || undefined}
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              e.currentTarget.setPointerCapture(e.pointerId);
              setDrag({ index: b.index, y: e.clientY, start: net.widths[b.index], units: net.widths[b.index] });
            }}
            onPointerMove={(e) => drag?.index === b.index && setDrag({ ...drag, units: dragUnits(drag.start, e.clientY - drag.y, e.shiftKey) })}
            onPointerUp={() => {
              if (drag?.index !== b.index) return;
              setDrag(null);
              setUnits(b.index, drag.units);
            }}
            onPointerCancel={() => setDrag(null)}
            onContextMenu={(e) => {
              e.preventDefault();
              setUnits(b.index, NETWORK.width.default);
            }}
            {...helpAttrs(`Layer ${b.index + 1}`, `${b.units} units: taller means more.`, `Drag up or down (40 px doubles), \`Shift\` for fine · Right-click goes back to ${NETWORK.width.default}`)}
          >
            <rect className="net-bar-hit" x={b.x - 14} y={b.top - 16} width="28" height={b.h + 16} />
            <rect className="net-bar" x={b.x - 9} y={b.top} width="18" height={b.h} rx="4" />
            {Array.from({ length: Math.min(b.units, 24) }, (_, k) => {
              const y = b.top + 4 + ((b.h - 8) * (k + 0.5)) / Math.min(b.units, 24);
              return <line key={k} className="net-tick" x1={b.x - 5} x2={b.x + 5} y1={y} y2={y} />;
            })}
            <text className="net-units" x={b.x} y={b.top - 5} textAnchor="middle">
              {b.units}
            </text>
          </g>
          {(() => {
            const glyph = layerGlyph(net, b.index);
            const name = glyph.name === "none" ? "linear" : glyph.name;
            return (
              <g
                className="net-glyph"
                data-fixed={glyph.cycles ? undefined : ""}
                data-link={`act:${b.index}`}
                data-link-also={b.link}
                role={glyph.cycles ? "button" : undefined}
                onClick={glyph.cycles ? () => onCycleAct(b.index) : undefined}
                {...helpAttrs(
                  "Activation",
                  glyph.cycles
                    ? `Layer ${b.index + 1}'s activation, ${name}: ${activationHelp(glyph.name)}. The weights stay.`
                    : net.activation === "mfn"
                      ? `A filter network multiplies a sine wave of the inputs into every layer. Pick Tanh to choose activations.`
                      : `A sine network (SIREN) is sine on every layer. Pick Tanh under Activation family to choose each layer's activation.`,
                  glyph.cycles ? "Click for the next one" : undefined,
                )}
              >
                <rect x={b.x - 15} y={b.top + b.h + 5} width="30" height="18" rx="3" />
                <path d={activationPath(glyph.name, b.x - 12, b.top + b.h + 6, 24, 16)} />
              </g>
            );
          })()}
        </g>
      ))}
      <g className="net-addrm">
        <g role="button" data-off={net.widths.length >= MOST_LAYERS || undefined} onClick={() => net.widths.length < MOST_LAYERS && onWidths(addLayer(net.widths))} {...helpAttrs("Add a layer", "One more layer at the end, as wide as the last: it starts as a pass-through, so the picture stays.")}>
          <rect x={PILL_W + 30} y={H - 16} width="16" height="14" rx="3" />
          <text x={PILL_W + 38} y={H - 5} textAnchor="middle">+</text>
        </g>
        <g role="button" data-off={net.widths.length <= 1 || undefined} onClick={() => net.widths.length > 1 && onWidths(net.widths.slice(0, -1))} {...helpAttrs("Remove a layer", "Takes away the last layer; the others keep their trained weights.")}>
          <rect x={PILL_W + 50} y={H - 16} width="16" height="14" rx="3" />
          <text x={PILL_W + 58} y={H - 5} textAnchor="middle">−</text>
        </g>
      </g>
      <text className="net-count" x={w - 2} y={H - 2} textAnchor="end">
        {paramShort(paramTotal(net))}
      </text>
    </svg>
    </div>
  );
}
