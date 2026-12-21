// The Train tab's way to the learning rates set by column, neuron or weight: a button that opens the
// weights drawer's gradient view, where the wheel or a drag sets them, and a marker wherever they are
// customised, which opens that view too.
import type { CPPNLayer } from "../protocol";
import { helpAttrs } from "../kit/help";
import { useApp } from "../state/store";
import { Button } from "./controls";
import { CloseIcon, RateIcon } from "./icons";
import { Setting } from "../kit/Setting";
import { TRAIN } from "../settings/train";
import { outColumn, rateOf } from "../weights/rates";

/** Opens the weights drawer in its ∇ view, where the rates are set. */
function useOpenRates() {
  const setMode = useApp((s) => s.setWeightsMode);
  const setOpen = useApp((s) => s.setWeightsOpen);
  return () => {
    setMode("g");
    setOpen(true);
  };
}

export function RatesMark({ layer }: { layer: CPPNLayer }) {
  const open = useOpenRates();
  const rates = layer.train?.rates ?? [];
  if (!rates.length) return null;
  const frozen = rates.filter((e) => e.frozen).length;
  return (
    <button type="button" className="rates-chip" onClick={open} {...helpAttrs("Custom learning rates", `${rates.length} set by column, neuron or weight${frozen ? `, ${frozen} frozen` : ""}.`, "Click opens them in ∇ Gradients")}>
      <RateIcon /> {rates.length} custom
    </button>
  );
}

export function RatesLink({ layer }: { layer: CPPNLayer }) {
  const open = useOpenRates();
  const sendCmd = useApp((s) => s.sendCmd);
  const rates = layer.train?.rates ?? [];
  return (
    <div className="row rates-row">
      <Button onClick={open} help="Opens ∇ Gradients under the canvas, where each column, neuron and weight can train at its own rate.">
        <RateIcon /> Change learning rates
      </Button>
      {rates.length > 0 && (
        <Button onClick={() => sendCmd({ op: "reset_rates", id: layer.id })} help="Every column, neuron and weight back to the layer's rate, none frozen. Undo brings them back.">
          <CloseIcon /> Reset rates
        </Button>
      )}
    </div>
  );
}

/** "Keep the colour layer fixed": whether the Out column is frozen, the same freeze as alt-click on
 * Out in ∇ Gradients. */
export function KeepColourFixed({ layer }: { layer: CPPNLayer }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const column = outColumn(layer.net);
  const frozen = !!rateOf(layer.train?.rates, column)?.frozen;
  return <Setting spec={TRAIN.freeze_readout} value={frozen} onChange={(on) => sendCmd({ op: "set_rate", id: layer.id, column, frozen: on })} />;
}
