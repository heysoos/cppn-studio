// Everything that shapes a CPPN layer's picture, one rail section at a time: Overview (the network
// diagram, scales, seed and presets), inputs (with Fourier features and the latent), output,
// architecture and weights. Settings come from settings/network.ts and share links with the
// diagram (see docs/ui-style.md).
import { useState } from "react";
import { ask, useUi } from "../actions";
import { Choice } from "../kit/Choice";
import { paletteCss } from "../palette/palette";
import { PaletteBar, PaletteWindow, WrapMix, paletteOf } from "../palette/PaletteWindow";
import { outputChannels, outputRestarts } from "../palette/window";
import { chooseImage } from "../net/socket";
import type { PresetRecipe } from "../presets";
import type { Command, CPPNLayer, ImageInput, NetworkSpec } from "../protocol";
import { randomLatent, randomWidths } from "../randomize";
import { newGestureId, useApp } from "../state/store";
import { helpAttrs } from "../kit/help";
import { Setting } from "../kit/Setting";
import { NETWORK } from "../settings/network";
import { Button, IconButton, LockButton, NumberField, Pair, Section } from "./controls";
import { DiceIcon, ExpandIcon, RailArchIcon, RailInputsIcon, RailWeightsIcon } from "./icons";
import { EquationWindow } from "./EquationWindow";
import { FourierSettings, LatentSettings } from "./InputParts";
import { Thumb } from "./LayersPanel";
import { Rail } from "./Rail";
import { InputsEditor, rollInputs } from "./InputsEditor";
import { ImageInputRow } from "./ImageInputRow";
import { inputColumns } from "../layers/imageInputs";
import { PresetGrid } from "./PresetGrid";
import { NetDiagram } from "./NetDiagram";
import { ActivationGlyph, defaultAct, nextAct, ShapeRows } from "./ShapeRows";
import { Variations } from "./Variations";
import { StartingWeights, WeightsActions } from "./StartingWeights";
import { setRail } from "../kit/rail";
import { NETWORK_SECTIONS, presetQuestion, rerolls, sectionFor } from "../kit/netEdit";

type NetProps = Extract<Command, { op: "set_net" }>["props"];

// Three discs sized to the tile's height, so all three show however wide the tile is.
const DISC = (colour: string, x: string, y: string) => `radial-gradient(circle at calc(50% ${x} * var(--tile-pic)) ${y}, ${colour} 0 calc(.28 * var(--tile-pic)), transparent calc(.28 * var(--tile-pic) + 1px))`;
const RGB_PICTURE = [DISC("var(--c-chan-r)", "- .22", "38%"), DISC("var(--c-chan-g)", "+ .22", "38%"), DISC("var(--c-chan-b)", "+ 0", "66%")].join(", ");

const newSeed = () => Math.floor(Math.random() * 1_000_000);
const ACTIVATION_ICON: Record<string, string> = { tanh: "tanh", sine: "sin", mfn: "gabor" };

export function NetworkTab({ layer }: { layer: CPPNLayer }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const [showVariations, setShowVariations] = useState(false);
  const paletteOpen = useUi((s) => s.dialog === "palette");
  const equationsOpen = useUi((s) => s.dialog === "equations");
  const net = layer.net;
  const id = layer.id;
  const set = (props: NetProps, gesture?: string) => sendCmd({ op: "set_net", id, props }, gesture);

  /** A new seed or new starting settings start a trained layer again: ask first. */
  const mayRestart = async () =>
    layer.trained_steps === 0 ||
    (await ask("Reroll this layer?", `It has been trained for ${layer.trained_steps} steps. This starts its weights again from the seed. Undo brings them back.`, "Reroll"));
  /** Reshaping keeps the trained weights that fit, so it needs no question. */
  const reshaped = () => {
    if (layer.trained_steps > 0) useApp.getState().notify("Reshaped · trained weights kept");
    return true;
  };
  /** Whether the change went ahead: a reroll of a trained layer asks first. */
  const restart = async (props: NetProps) => {
    if (rerolls(props) ? !(await mayRestart()) : !reshaped()) return false;
    set(props);
    return true;
  };
  /** A preset is the whole recipe (already merged with what is locked), its latent and its weights: one undo step. */
  const applyPreset = async (recipe: PresetRecipe, name: string) => {
    const q = presetQuestion(name, layer.trained_steps);
    if (layer.trained_steps === 0 || (await ask(q.title, q.text, q.ok))) sendCmd({ op: "apply_preset", id, name: recipe.name, props: recipe.props, z: recipe.z });
  };
  /** No prompt for the colour model, which is tried out a lot: undo brings the training back. */
  const setOutput = (output: NetworkSpec["output"]) => {
    if (output === net.output) return;
    set({ output });
    if (outputRestarts(net.output, output)) reshaped();
  };
  const reseed = async (seed: number) => {
    if (await mayRestart()) sendCmd({ op: "reseed", id, seed });
  };

  const addImageInput = async () => {
    const asset = await chooseImage();
    if (asset && reshaped()) set({ image_inputs: [...net.image_inputs, { asset: asset.id, gain: 1 }] });
  };

  /** New seed, shape, inputs, input scale and latent in one undo step; anything locked stays as it is. */
  const randomize = async () => {
    if (!(await mayRestart())) return;
    const locks = useApp.getState().locks;
    const locked = (name: string) => !!locks[`${id}/${name}`];
    const gesture = newGestureId();
    const props: NetProps = {};
    const fixed = new Map<number, number>();
    net.widths.forEach((w, i) => locked(`w${i}`) && fixed.set(i, w));
    if (!locked("shape")) props.widths = randomWidths(inputColumns(net), net.z_dim, fixed);
    const inputs = rollInputs(net.inputs, (i) => locked(`input${i}`) || locked("inputs"), net.normalize_inputs);
    if (inputs.join("\n") !== net.inputs.join("\n")) props.inputs = inputs;
    if (!locked("zoom")) props.coord_scale = +Math.exp(Math.log(0.6) + Math.random() * Math.log(8 / 0.6)).toFixed(2);
    if (Object.keys(props).length) set(props, gesture);
    if (!locked("seed")) {
      sendCmd({ op: "reseed", id, seed: newSeed() }, gesture);
      if (locked("latent")) sendCmd({ op: "set_z", id, z: layer.z }, gesture); // a new seed draws a new latent
    } else if (!locked("latent")) sendCmd({ op: "set_z", id, z: randomLatent(layer.z.length) }, gesture);
  };

  const cycleAct = (i: number) => {
    const act = (j: number) => net.activations?.[j] ?? defaultAct(j);
    set({ activations: net.widths.map((_, j) => (j === i ? nextAct(act(i)) : act(j))) });
  };
  /** A diagram pill was clicked: open its section, bring its setting into view and start editing it. */
  const pick = (link: string) => {
    setRail("network", sectionFor(link));
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        const el = [...document.querySelectorAll<HTMLElement>(`[data-link="${link}"]`)].find((e) => !e.closest(".net-diagram"));
        if (!el) return;
        el.scrollIntoView({ block: "center", behavior: "smooth" });
        const field = el.querySelector<HTMLInputElement | HTMLTextAreaElement>("input:not([type=range]), textarea");
        field?.focus({ preventScroll: true });
        field?.select();
        el.removeAttribute("data-flash");
        void el.offsetWidth; // restart the flash
        el.setAttribute("data-flash", "");
        setTimeout(() => el.removeAttribute("data-flash"), 1000);
      }),
    );
  };
  const imageRows = net.image_inputs.map((_, i) => {
      const replace = (input: ImageInput) => net.image_inputs.map((x, j) => (j === i ? input : x));
      return (
        <ImageInputRow
          key={i}
          layer={layer}
          index={i}
          onChange={(input, g) => set({ image_inputs: replace(input) }, g)}
          onChannels={(channels) => void restart({ image_inputs: replace({ ...net.image_inputs[i], channels }) })}
          onRemove={() => void restart({ image_inputs: net.image_inputs.filter((_, j) => j !== i) })}
        />
      );
    });
  const lockedWidths = () => new Map(net.widths.flatMap((w, i) => (useApp.getState().locks[`${id}/w${i}`] ? [[i, w] as [number, number]] : [])));
  const outputPictures: Record<NetworkSpec["output"], string> = {
    rgb: RGB_PICTURE + ", var(--c-well)",
    oklab: "radial-gradient(closest-side, var(--c-ink-faint), transparent), var(--g-oklab-wheel)",
    evenlab: "radial-gradient(closest-side, var(--c-ink-faint), transparent), var(--g-evenlab-wheel)",
    hsv: "radial-gradient(closest-side, var(--c-ink-faint), transparent), var(--g-hue-wheel)",
    mono: paletteCss(paletteOf(net), 16),
  };

  const editor = (full: boolean) => (
    <InputsEditor layer={layer} setNet={set} mayRestart={async () => reshaped()} onAddImage={() => void addImageInput()} full={full}>
      {imageRows}
    </InputsEditor>
  );
  const fourierAndLatent = (
    <>
      <FourierSettings layer={layer} restart={restart} />
      <LatentSettings layer={layer} restart={restart} />
    </>
  );
  const inputsSection = (
    <Section
      fixed
      title="Inputs"
      actions={
        <div className="row">
          <Button onClick={() => useUi.getState().open(equationsOpen ? null : "equations")} help="Inputs in a bigger window, with the functions, Fourier and latent.">
            <ExpandIcon /> Editor
          </Button>
          <LockButton lockKey={`${id}/inputs`} what="All inputs" />
        </div>
      }
    >
      {editor(false)}
      {fourierAndLatent}
    </Section>
  );

  return (
    <>
    <Rail
      tab="network"
      first={NETWORK_SECTIONS[0]}
      items={[
        {
          name: "Overview",
          icon: <Thumb layer={layer} view="rail" />,
          help: "The network at a glance, its scales and seed, and the presets.",
          content: (
            <>
              <Section
                fixed
                title="Overview"
                actions={
                  <div className="row">
                    <IconButton title="Randomise architecture" help="Randomises the architecture only: the number and widths of the hidden layers. Locked layers stay." onClick={() => void restart({ widths: randomWidths(inputColumns(net), net.z_dim, lockedWidths()) })}>
                      <DiceIcon />
                    </IconButton>
                    <LockButton lockKey={`${id}/shape`} what="The whole shape" />
                  </div>
                }
              >
                <NetDiagram layer={layer} onCycleAct={cycleAct} onWidths={(widths) => void restart({ widths })} onOutput={(output) => void restart({ output })} onPick={pick} />
                <Pair>
                  <Setting spec={NETWORK.zoom} value={net.coord_scale} lockKey={`${id}/zoom`} onChange={(coord_scale, g) => set({ coord_scale }, g)} />
                  <Setting spec={NETWORK.z_scale} label="Latent scale" link="z" value={net.z_scale} onChange={(z_scale, g) => set({ z_scale }, g)} />
                </Pair>
                <div className="row seed-row" {...helpAttrs("Seed", "Picks the starting weights. Same seed, same picture.")}>
                  <NumberField label="Seed" value={net.seed} digits={0} onCommit={(seed) => void reseed(Math.round(seed))} />
                  <IconButton title="Randomise seed" help="Randomises the seed only: new starting weights, same architecture and inputs." onClick={() => void reseed(newSeed())}>
                    <DiceIcon />
                  </IconButton>
                  <LockButton lockKey={`${id}/seed`} what="Seed" />
                  <Button onClick={() => void randomize()} help="Randomises everything: seed, architecture, inputs, zoom and latent. Locked settings stay as they are.">
                    <DiceIcon /> Randomise
                  </Button>
                  <Button onClick={() => setShowVariations((v) => !v)} help="Browse alternatives side by side.">
                    {showVariations ? "Hide variations" : "Variations"}
                  </Button>
                </div>
                {showVariations && <Variations layer={layer} mayRestart={mayRestart} />}
              </Section>
              <Section fixed title="Presets" help="Built-in: a shape, the rest at defaults. Saved: shape, inputs, zoom, output; weights if kept, else from the seed.">
                <PresetGrid layer={layer} onApply={(recipe, name) => void applyPreset(recipe, name)} />
              </Section>
            </>
          ),
        },
        { name: "Inputs", icon: <RailInputsIcon />, content: inputsSection },
        {
          name: "Output",
          icon: <i className="rail-swatch" />,
          content: (
            <Section fixed title="Output" actions={<LockButton lockKey={`${id}/output`} what="Colour output" />}>
              <div data-link="out">
                <Setting spec={NETWORK.output} bare value={net.output} columns={3} options={NETWORK.output.options.map((o) => ({ ...o, picture: outputPictures[o.value], link: "out" }))} onChange={setOutput} />
              </div>
              <div className="kit-block">
                <div className="kit-label">Alpha</div>
                <Choice
                  label="Alpha"
                  help={NETWORK.alpha.help}
                  value={net.alpha ? "on" : "off"}
                  options={[
                    { value: "off", label: "Opaque", picture: "var(--c-ink-faint)" },
                    { value: "on", label: "See-through", picture: "radial-gradient(circle, var(--c-ink-faint) 0 40%, transparent 42%), var(--checker)" },
                  ]}
                  onPick={(v) => void restart({ alpha: v === "on" })}
                  onReset={() => void restart({ alpha: false })}
                />
              </div>
              <div className="chan-line" {...helpAttrs("Network outputs", "What the network's last layer puts out, one value per pixel each.")}>
                Outputs
                {outputChannels(net.output, net.alpha).map((c) => (
                  <span key={c.letter} className="chan" style={{ background: c.fill }}>
                    {c.letter}
                  </span>
                ))}
              </div>
              {net.output === "mono" && (
                <div className="kit-block">
                  <PaletteBar pal={paletteOf(net)} onOpen={() => useUi.getState().open("palette")} />
                  <WrapMix pal={paletteOf(net)} onChange={(props) => set(props)} />
                </div>
              )}
              {paletteOpen && net.output === "mono" && <PaletteWindow layer={layer} onClose={() => useUi.getState().open(null)} />}
            </Section>
          ),
        },
        {
          name: "Architecture",
          label: "Arch.",
          icon: <RailArchIcon />,
          content: (
            <Section fixed title="Architecture">
              <ShapeRows layer={layer} onWidths={(widths) => void restart({ widths })} onActivations={(activations) => set({ activations })} />
              <Setting
                spec={NETWORK.activation}
                value={net.activation}
                columns={3}
                options={NETWORK.activation.options.map((o) => ({ ...o, icon: <ActivationGlyph name={ACTIVATION_ICON[o.value]} width={48} height={20} /> }))}
                onChange={(activation) => void restart(activation === "tanh" ? { activation } : { activation, fourier: false })}
              />
              {net.activation === "mfn" ? (
                <Setting spec={NETWORK.mfn_omega} value={net.first_omega0} onChange={(first_omega0) => void restart({ first_omega0 })} />
              ) : net.activation === "sine" ? (
                <Pair>
                  <Setting spec={NETWORK.first_omega0} value={net.first_omega0} onChange={(first_omega0) => void restart({ first_omega0 })} />
                  <Setting spec={NETWORK.hidden_omega0} value={net.hidden_omega0} onChange={(hidden_omega0) => void restart({ hidden_omega0 })} />
                </Pair>
              ) : null}
            </Section>
          ),
        },
        {
          name: "Weights",
          icon: <RailWeightsIcon />,
          help: "Shows this section and opens the weights under the canvas.",
          onEnter: () => useApp.getState().setWeightsOpen(true),
          content: (
            <Section fixed title="Weights" actions={<WeightsActions layer={layer} />}>
              <StartingWeights layer={layer} restart={restart} reseed={() => void reseed(newSeed())} />
            </Section>
          ),
        },
      ]}
    />
    {equationsOpen && <EquationWindow inputs={editor(true)} side={fourierAndLatent} onClose={() => useUi.getState().open(null)} />}
    </>
  );
}
