// Parts of the Inputs section that the equation editor window shows too: the Fourier features
// and the latent.
import type { Command, CPPNLayer } from "../protocol";
import { Bars } from "../kit/Bars";
import { Constellation } from "../kit/Constellation";
import { FourierPicture, WaveMix } from "../kit/FourierPicture";
import { Setting } from "../kit/Setting";
import { useTrainedLatent } from "../latent/trained";
import { randomLatent } from "../randomize";
import { NETWORK } from "../settings/network";
import { useApp } from "../state/store";
import { IconButton, LockButton, Pair } from "./controls";
import { DiceIcon, SnapBackIcon, ZeroIcon } from "./icons";

type NetProps = Extract<Command, { op: "set_net" }>["props"];
type Restart = (props: NetProps) => Promise<boolean>;

/** Fourier features: tanh networks only (sine and Gabor make their own waves). */
export function FourierSettings({ layer, restart }: { layer: CPPNLayer; restart: Restart }) {
  const net = layer.net;
  if (net.activation !== "tanh") return null;
  return (
    <>
      <div className="kit-label sub">Fourier features</div>
      <Setting spec={NETWORK.fourier} value={net.fourier} onChange={(fourier) => void restart({ fourier })} />
      {net.fourier && (
        <>
          <Setting
            spec={NETWORK.fourier_mode}
            value={net.fourier_mode ?? "classic"}
            columns={5}
            options={NETWORK.fourier_mode.options.map((o) => ({ ...o, icon: <WaveMix mode={o.value} scale={net.fourier_scale} seed={net.seed} reach={net.coord_scale} /> }))}
            onChange={(fourier_mode) => void restart({ fourier_mode })}
          />
          <Pair>
            <Setting spec={NETWORK.fourier_dim} value={net.fourier_dim} onChange={(v) => void restart({ fourier_dim: Math.max(1, Math.round(v)) })} />
            <Setting spec={NETWORK.fourier_scale} value={net.fourier_scale} onChange={(fourier_scale) => void restart({ fourier_scale })} />
          </Pair>
          <FourierPicture count={net.fourier_dim} scale={net.fourier_scale} seed={net.seed} reach={net.coord_scale} mode={net.fourier_mode ?? "classic"} />
        </>
      )}
    </>
  );
}

/** The latent: its values, its size, and snap back / randomise / zero / lock beside its label. */
export function LatentSettings({ layer, restart }: { layer: CPPNLayer; restart: Restart }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const trainedZ = useTrainedLatent(layer.id);
  const id = layer.id;
  const setZ = (index: number, value: number, gesture: string) => {
    const z = layer.z.slice();
    z[index] = value;
    sendCmd({ op: "set_z", id, z }, gesture);
  };
  return (
    <>
      <div className="kit-label sub">
        Latent
        <span className="row">
          {trainedZ && trainedZ.length === layer.z.length && (
            <IconButton title="Back to the trained values" help="The latent values this layer last trained with." disabled={trainedZ.every((v, i) => v === layer.z[i])} onClick={() => sendCmd({ op: "set_z", id, z: trainedZ })}>
              <SnapBackIcon />
            </IconButton>
          )}
          <IconButton title="Randomise latent" help="Randomises the latent vector only." onClick={() => sendCmd({ op: "set_z", id, z: randomLatent(layer.z.length) })}>
            <DiceIcon />
          </IconButton>
          <IconButton title="Zero" help="Set every latent value to zero." onClick={() => sendCmd({ op: "set_z", id, z: layer.z.map(() => 0) })}>
            <ZeroIcon />
          </IconButton>
          <LockButton lockKey={`${id}/latent`} what="The latent" />
        </span>
      </div>
      {layer.z.length >= 3 ? (
        <Constellation values={layer.z} min={NETWORK.latent.min} max={NETWORK.latent.max} resetTo={NETWORK.latent.default} trained={trainedZ} link="z" onChange={(z, g) => sendCmd({ op: "set_z", id, z }, g)} />
      ) : (
        <Bars values={layer.z} min={NETWORK.latent.min} max={NETWORK.latent.max} resetTo={NETWORK.latent.default} label="Latent" help="Each bar is one latent value. Changing them morphs the picture without changing its character." link="z" onChange={setZ} />
      )}
      <Setting spec={NETWORK.z_dim} value={layer.net.z_dim} onChange={(v) => void restart({ z_dim: Math.max(1, Math.round(v)) })} />
    </>
  );
}
