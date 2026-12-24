// The Train tab's Optimiser section: how steps are taken, the chosen one's own settings, and what the
// weights must keep.
import type { TrainSpec } from "../protocol";
import { Setting } from "../kit/Setting";
import { useWidth } from "../kit/useWidth";
import { helpAttrs } from "../kit";
import { TRAIN } from "../settings/train";
import { bandPaths } from "../kit/slack";

type Props = { spec: TrainSpec; set: (props: Partial<TrainSpec>, gesture?: string) => void };

export function OptimiserSettings({ spec, set }: Props) {
  return (
    <>
      <Setting bare columns={3} spec={TRAIN.optimizer} value={spec.optimizer} onChange={(optimizer) => set({ optimizer: optimizer as TrainSpec["optimizer"] })} />
      {spec.optimizer === "adam" && <Setting spec={TRAIN.adam_momentum} value={spec.adam_momentum} onChange={(adam_momentum, g) => set({ adam_momentum }, g)} />}
      {spec.optimizer === "sgd" && <Setting spec={TRAIN.sgd_momentum} value={spec.sgd_momentum} onChange={(sgd_momentum, g) => set({ sgd_momentum }, g)} />}
      {spec.optimizer === "muon" && <Setting spec={TRAIN.muon_momentum} value={spec.muon_momentum} onChange={(muon_momentum, g) => set({ muon_momentum }, g)} />}
      {spec.optimizer === "langevin" && <Setting spec={TRAIN.temperature} value={spec.temperature} onChange={(temperature, g) => set({ temperature }, g)} />}
      <Setting spec={TRAIN.weight_constraint} value={spec.weight_constraint} onChange={(v) => set({ weight_constraint: v as TrainSpec["weight_constraint"] })} />
      {spec.weight_constraint === "singular" && (
        <>
          <Setting spec={TRAIN.constraint_strength} value={spec.constraint_strength} onChange={(constraint_strength, g) => set({ constraint_strength }, g)} />
          <Band strength={spec.constraint_strength} />
        </>
      )}
    </>
  );
}

const HEIGHT = 56;

/** A layer's singular values, largest first, and how far from them the strength lets training go. */
function Band({ strength }: { strength: number }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const { line, band } = bandPaths(strength, width, HEIGHT);
  return (
    <div ref={ref} className="constraint-band" {...helpAttrs("Singular values", "A layer's original strengths, largest first. The shaded band is how far training may take them.")}>
      <svg width={width} height={HEIGHT} aria-hidden="true">
        <path className="band" d={band} />
        <path className="line" d={line} />
      </svg>
    </div>
  );
}
