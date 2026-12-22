// Properties every layer has: its name, where it sits, and its mask. Colour is in the Effects tab.
import { helpAttrs } from "../kit/help";
import { PLACED, sizeOf, withSize } from "../gl/affine";
import { applyMask, chooseTool } from "../actions";
import { chooseImage } from "../net/socket";
import type { Command, Layer, Transform } from "../protocol";
import { LAYER } from "../settings/layer";
import { useApp } from "../state/store";
import { Block, Choice, Setting } from "../kit";
import { Button, Section } from "./controls";
import { maskLayers, maskTile, type MaskTile } from "../layers/maskSources";
import { marks } from "../state/store";
import { TextSettings } from "../text/CharacterBar";
import { Icon } from "../effects/icons";
import { BrushIcon, ImageIcon, LayerIcon, MaskIcon, NoneIcon, SnapBackIcon } from "./icons";

const SOURCE_TILES: { value: MaskTile; label: string; help: string; icon: JSX.Element }[] = [
  { value: "none", label: "None", help: "No mask: the whole layer shows.", icon: <NoneIcon /> },
  { value: "image", label: "Image", help: "An image file decides where the layer shows.", icon: <ImageIcon /> },
  { value: "pixels", label: "Pixels", help: "Paint the mask with the brush: it hides, or with Reveal shows again.", icon: <BrushIcon /> },
  { value: "layer", label: "Layer", help: "A layer's picture, kept live: a CPPN layer's mask follows its network.", icon: <LayerIcon /> },
];

type LayerProps = Extract<Command, { op: "set_layer" }>["props"];
type MaskProps = Extract<Command, { op: "set_mask_props" }>["props"];

export function LayerTab({ layer }: { layer: Layer }) {
  const sendCmd = useApp((s) => s.sendCmd);
  const set = (props: LayerProps, gesture?: string) =>
    sendCmd({ op: "set_layer", id: layer.id, props }, gesture);
  const t = layer.transform;
  const moved = t.tx !== 0 || t.ty !== 0 || t.rotation !== 0 || t.scale_x !== 1 || t.scale_y !== 1;

  const importMask = async () => {
    const asset = await chooseImage();
    if (asset)
      sendCmd({
        op: "set_mask",
        id: layer.id,
        mask: { asset: asset.id, channel: asset.hasAlpha ? "alpha" : "luma" },
      });
  };
  const layers = useApp((s) => s.doc?.layers ?? []);
  const mask = layer.mask;
  const fromLayer = !!mask?.layer;
  const painting = useApp((s) => marks(s.tool) && s.brush.on === "mask");
  const setBrush = useApp((s) => s.setBrush);
  const tile = maskTile(layer, painting);
  const fromLayerId = (value: string) =>
    sendCmd({ op: "set_mask", id: layer.id, mask: { layer: value, channel: mask?.channel ?? "luma", invert: mask?.invert ?? false } });
  const pickTile = (value: MaskTile) => {
    if (value === tile) return;
    if (value === "none") sendCmd({ op: "set_mask", id: layer.id, mask: null });
    else if (value === "image") void importMask();
    else if (value === "pixels") {
      chooseTool("brush", () => setBrush({ on: "mask", erase: true }));
    } else if (!fromLayer) fromLayerId(layer.id);
  };
  const setMask = (props: MaskProps, gesture?: string) =>
    sendCmd({ op: "set_mask_props", id: layer.id, props }, gesture);

  return (
    <>
      <div className="layer-name-field-wrap">
        <input
          key={`${layer.id}:${layer.name}`}
          className="text layer-name-field"
          aria-label="Layer name"
          {...helpAttrs("Layer name", "What the layer is called in the Layers list.", "`Enter` renames · `Esc` cancels")}
          defaultValue={layer.name}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
            if (e.key === "Escape") {
              (e.target as HTMLInputElement).value = layer.name;
              (e.target as HTMLInputElement).blur();
            }
            e.stopPropagation();
          }}
          onBlur={(e) => {
            const name = e.target.value.trim();
            if (name && name !== layer.name) set({ name });
            else e.target.value = layer.name;
          }}
        />
      </div>
      {layer.kind === "text" && <TextSettings layer={layer} />}

      {/* a group has no place of its own to set: moving it moves what it holds */}
      {layer.kind !== "group" && <Section
        title="Position"
        actions={
          moved && (
            <Button
              onClick={() =>
                set({ transform: { ...PLACED } })
              }
              title="Put the layer back where it started"
            >
              <SnapBackIcon />
              Reset
            </Button>
          )
        }
      >
        <TransformGrid
          transform={t}
          onChange={(transform, g) => set({ transform }, g)}
        />
      </Section>}

      <Section
        title="Mask"
        icon={<MaskIcon />}
        help="Chooses where this layer shows: an image, another layer as it looks (live), or this layer's own picture."
      >
        <Block label="Source" help="Where the mask comes from: nothing, an image, the brush, or a layer's picture kept live.">
          <Choice
            look="tiles"
            options={SOURCE_TILES}
            value={tile}
            label="Source"
            help="Where the mask comes from: nothing, an image, the brush, or a layer's picture kept live."
            onPick={pickTile}
            onReset={() => mask && sendCmd({ op: "set_mask", id: layer.id, mask: null })}
          />
        </Block>
        {fromLayer && (
          <div className="mask-layers">
            <Choice
              options={maskLayers(layer, layers)}
              value={mask!.layer!}
              label="Mask layer"
              help="The layer whose picture is the mask, as it looks now."
              onPick={(value) => value !== mask!.layer && fromLayerId(value)}
            />
          </div>
        )}
        {mask ? (
          <>
            <Setting
              spec={LAYER.mask_channel}
              value={mask.channel}
              onChange={(channel) => setMask({ channel })}
            />
            <Setting
              spec={LAYER.mask_invert}
              value={mask.invert}
              onChange={(invert) => setMask({ invert })}
            />
            {!fromLayer && (
              <>
                <Setting
                  spec={LAYER.mask_linked}
                  value={mask.linked}
                  onChange={(linked) => setMask({ linked })}
                />
                <TransformGrid
                  transform={mask.transform}
                  onChange={(transform, g) => setMask({ transform }, g)}
                />
                <Button onClick={importMask}>
                  <ImageIcon />
                  Replace image
                </Button>
              </>
            )}
            {layer.kind !== "group" && <Button
              onClick={() => applyMask(layer.id)}
              help="Bakes the mask into the pixels and removes it. A CPPN becomes a pixel layer. Effects then act on the masked pixels."
            >
              <Icon name="apply" size={16} />
              Apply mask
            </Button>}
          </>
        ) : null}
      </Section>
    </>
  );
}

function TransformGrid({
  transform: t,
  onChange,
}: {
  transform: Transform;
  onChange: (patch: Partial<Transform>, gesture?: string) => void;
}) {
  return (
    <div className="kit-grid-2">
      <Setting
        spec={LAYER.tx}
        value={t.tx}
        onChange={(tx, g) => onChange({ tx }, g)}
      />
      <Setting
        spec={LAYER.ty}
        value={t.ty}
        onChange={(ty, g) => onChange({ ty }, g)}
      />
      <Setting
        spec={LAYER.rotation}
        value={t.rotation}
        onChange={(rotation, g) => onChange({ rotation }, g)}
      />
      <Setting
        spec={LAYER.scale}
        value={sizeOf(t)}
        onChange={(scale, g) => {
          const { scale_x, scale_y } = withSize(t, scale); // the stretch and any flip stay
          onChange({ scale_x, scale_y }, g);
        }}
      />
    </div>
  );
}
