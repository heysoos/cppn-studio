// Where a layer's weights stand, as a coloured chip (Seed, Preset, Trained, Edited, or Training while
// it trains), and the icon buttons that put them back to a restore point or to zero. Shown in the
// Network tab's Weights section and in the weights drawer's header.
import type { ReactNode } from "react";
import type { CPPNLayer } from "../protocol";
import { helpAttrs } from "../kit/help";
import { useApp } from "../state/store";
import type { RestorePoint, WeightsStatus, WeightsView } from "../weights/view";
import { CloseIcon, PresetIcon, SeedIcon, TrainedIcon, ZeroIcon } from "./icons";

const NAMES: Record<WeightsStatus, string> = { seed: "Seed", preset: "Preset", trained: "Trained", edited: "Edited", training: "Training" };

export function StatusChip({ layer, view }: { layer: CPPNLayer; view: WeightsView | null }) {
  const training = useApp((s) => (s.training?.layer === layer.id && s.training.status === "running" ? s.training.step : null));
  if (!view) return null;
  const status: WeightsStatus = training !== null ? "training" : view.status;
  const detail = { seed: `#${layer.net.seed}`, preset: "", trained: layer.trained_steps ? `${layer.trained_steps.toLocaleString()} steps` : "", edited: "by hand", training: `${(training ?? 0).toLocaleString()} steps` }[status];
  const help = {
    seed: "The weights as the seed draws them.",
    preset: "The weights the preset came with.",
    trained: "The weights where training stopped.",
    edited: "Changed by hand since the last restore point.",
    training: "Training is changing the weights now.",
  }[status];
  return (
    <span className="weights-chip" data-status={status} {...helpAttrs(NAMES[status], help)}>
      {status === "training" && <b className="weights-pulse" />}
      {NAMES[status]} {detail && <i>{detail}</i>}
    </span>
  );
}

const POINTS: { to: RestorePoint; icon: ReactNode; title: string; help: string }[] = [
  { to: "seed", icon: <SeedIcon />, title: "Back to the seed", help: "Every weight as the seed draws it, the chosen way." },
  { to: "preset", icon: <PresetIcon />, title: "Back to the preset", help: "The weights the preset came with." },
  { to: "trained", icon: <TrainedIcon />, title: "Back to the trained weights", help: "Where training last stopped." },
];

/** One icon per restore point the layer has, then Zero, and in the drawer a Close button. */
export function RestoreIcons({ layer, view, onClose }: { layer: CPPNLayer; view: WeightsView; onClose?: () => void }) {
  const sendCmd = useApp((s) => s.sendCmd);
  return (
    <span className="weights-restore" role="group" aria-label="Restore weights">
      {POINTS.filter((p) => view.restore.includes(p.to)).map((p) => (
        <button key={p.to} type="button" className="restore-icon" data-point={p.to} aria-label={p.title} onClick={() => sendCmd({ op: "reset_weights", id: layer.id, to: p.to })} {...helpAttrs(p.title, p.help, "Undo brings your edits back")}>
          {p.icon}
        </button>
      ))}
      <button type="button" className="restore-icon" data-point="zero" aria-label="Zero" onClick={() => sendCmd({ op: "reset_weights", id: layer.id, to: "zero" })} {...helpAttrs("Zero", "Every weight and bias to zero: a flat picture.", "Undo brings your edits back")}>
        <ZeroIcon />
      </button>
      {onClose && (
        <>
          <span className="restore-sep" />
          <button type="button" className="restore-icon" aria-label="Close" onClick={onClose} {...helpAttrs("Close", "Hides the weights. Your edits stay.")}>
            <CloseIcon />
          </button>
        </>
      )}
    </span>
  );
}

/** The newest restore point: what right-click goes back to. */
export const latestPoint = (view: WeightsView): RestorePoint => view.restore[view.restore.length - 1] ?? "seed";
export const pointName = (p: RestorePoint) => ({ seed: "seed", preset: "preset", trained: "trained" })[p];
