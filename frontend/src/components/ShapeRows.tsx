// One row per hidden layer: a meter for its units (drag, Alt-click to lock) and a chip showing its
// activation as a curve (click for the next one). Rows share links with the network diagram.
import type { CPPNLayer } from "../protocol";
import { MAX_LAYERS, MAX_WIDTH, MIN_WIDTH } from "../randomize";
import { helpAttrs } from "../kit/help";
import { ACTIVATIONS, ACTIVATION_LABEL, activationHelp, activationPath } from "../kit/glyphs";
import { NETWORK } from "../settings/network";
import { Button, Slider } from "./controls";

export const defaultAct = (i: number) => (i === 0 ? "none" : "tanh");
export const nextAct = (name: string) => ACTIVATIONS[(ACTIVATIONS.indexOf(name as (typeof ACTIVATIONS)[number]) + 1) % ACTIVATIONS.length];

export function ActivationGlyph({ name, width = 26, height = 16 }: { name: string; width?: number; height?: number }) {
  return (
    <svg className="act-glyph" width={width} height={height} aria-hidden>
      <path d={activationPath(name, 2, 1, width - 4, height - 2)} />
    </svg>
  );
}

export function ShapeRows({ layer, onWidths, onActivations }: { layer: CPPNLayer; onWidths: (widths: number[]) => void; onActivations: (activations: string[]) => void }) {
  const net = layer.net;
  const widths = net.widths;
  const act = (i: number) => net.activations?.[i] ?? defaultAct(i);
  const setAct = (i: number, value: string) => onActivations(widths.map((_, j) => (j === i ? value : act(j))));
  return (
    <div className="shape">
      {widths.map((width, i) => (
        <div className="shape-layer" key={i} data-link={`layer:${i}`}>
          <Slider
            label={`Layer ${i + 1}`}
            value={width}
            min={MIN_WIDTH - 1}
            max={MAX_WIDTH * 2}
            log
            step={1}
            digits={0}
            suffix=" units"
            commitOnRelease
            resetTo={NETWORK.width.default}
            lockKey={`${layer.id}/w${i}`}
            help={NETWORK.width.help}
            link={`layer:${i}`}
            onChange={(v) => onWidths(widths.map((w, j) => (j === i ? Math.max(1, Math.round(v)) : w)))}
          />
          {net.activation === "tanh" && (
            <button
              type="button"
              className="shape-act"
              data-link={`act:${i}`}
              data-link-also={`layer:${i}`}
              data-changed={act(i) !== defaultAct(i) || undefined}
              {...helpAttrs("Activation", `Layer ${i + 1}'s activation: ${activationHelp(act(i))}. The weights stay.`, "Click for the next one · Right-click resets")}
              onClick={() => setAct(i, nextAct(act(i)))}
              onContextMenu={(e) => {
                e.preventDefault();
                setAct(i, defaultAct(i));
              }}
            >
              <ActivationGlyph name={act(i)} />
              <span>{ACTIVATION_LABEL[act(i)] ?? act(i)}</span>
            </button>
          )}
        </div>
      ))}
      <div className="row shape-foot">
        <Button disabled={widths.length >= MAX_LAYERS * 4} onClick={() => onWidths([...widths, widths[widths.length - 1]])} help="Add a layer at the end.">
          + Layer
        </Button>
        <Button disabled={widths.length <= 1} onClick={() => onWidths(widths.slice(0, -1))} help="Remove the last layer.">
          − Layer
        </Button>
      </div>
    </div>
  );
}
