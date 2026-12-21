// Network presets as pictures: each tile is what choosing that preset gives. A preset resets the
// whole recipe (inputs, zoom, colour output, shape …) except what is locked, and the tiles are
// drawn with the locked settings merged in, so they always show the picture a click would make.
// The trained presets come first (they bring their weights and latent), then the plain shapes,
// then the ones you saved. A tile shows the preset's network alone, without the layer's effects:
// at tile size an effect's detail (halftone dots, grain) falls below a pixel and only half of it shows.
import { useEffect, useMemo, useRef, useState } from "react";
import { onFrame, onMessage, send } from "../net/socket";
import { lockedNames, presetRecipe, recipeMatches, type PresetRecipe } from "../presets";
import type { CPPNLayer } from "../protocol";
import { drawOwnLook, rawPicture, type Look, type RawPicture } from "../render/ownLook";
import { useApp } from "../state/store";
import { helpAttrs } from "../kit/help";
import { Button, pretty } from "./controls";
import { LockIcon } from "./icons";

const SIZE = 72;
const SETTLE_MS = 120; // a dragged slider asks for new tiles once, when it comes to rest
let presetReq = 3_000_000;

function lockLabel(name: string): string {
  const slot = /^(input|w)(\d+)$/.exec(name);
  if (slot) return `${slot[1] === "w" ? "layer" : "input"} ${+slot[2] + 1}`;
  return ({ inputs: "all inputs", shape: "the shape", output: "colour output" } as Record<string, string>)[name] ?? name;
}

export function PresetGrid({ layer, onApply }: { layer: CPPNLayer; onApply: (recipe: PresetRecipe, name: string) => void }) {
  const presets = useApp((s) => s.presets);
  const locks = useApp((s) => s.locks);
  const clearLocks = useApp((s) => s.clearLocks);
  const canvas = useApp((s) => s.doc!.canvas);
  const canvases = useRef(new Map<string, HTMLCanvasElement>());
  const raws = useRef(new Map<string, RawPicture>());
  const current = useRef(layer);
  current.current = layer;
  const [naming, setNaming] = useState<string | null>(null);
  const locked = lockedNames(layer.id, locks);
  const lockKey = locked.join("|");
  const recipes = useMemo(() => presets.map((preset) => presetRecipe(preset, layer, (name) => locked.includes(name))), [presets, layer.net, lockKey]);
  // Everything a tile depends on: the recipes as they would be applied, and what the layer adds to
  // them (seed, latent, image inputs, canvas shape). Any change redraws the tiles.
  const payload = JSON.stringify(recipes.map((r) => ({ name: r.name, net: r.props, z: r.z })));
  const own = JSON.stringify([layer.net.seed, layer.z, layer.net.image_inputs, canvas.width_px, canvas.height_px]);

  useEffect(() => {
    const req = ++presetReq;
    let order: string[] = [];
    raws.current.clear();
    const offMessage = onMessage((message) => {
      if (message.type === "variations" && message.req === req) order = message.names ?? [];
    });
    const offFrame = onFrame("variation", (frame) => {
      const name = order[frame.header.index ?? -1];
      if (frame.header.req !== req || name === undefined) return;
      raws.current.set(name, rawPicture(frame));
      drawOwnLook(canvases.current.get(name), raws.current.get(name), { ...current.current, effects_on: false } as Look); // the preset's network, without effects
    });
    const timer = setTimeout(() => send({ type: "variations", layer: layer.id, mode: "preset", size: SIZE, req, items: JSON.parse(payload) }), SETTLE_MS);
    return () => {
      clearTimeout(timer);
      offMessage();
      offFrame();
    };
  }, [layer.id, own, payload]);

  const save = () => {
    const name = (naming ?? "").trim();
    if (name) send({ type: "preset", action: "save", name, layer: layer.id });
    setNaming(null);
  };

  return (
    <div className="presets">
      {locked.length > 0 && (
        <div className="preset-locks">
          <LockIcon open={false} />
          <span {...helpAttrs("Locked", "Presets and Randomise keep locked settings; the pictures include them.")}>
            Locked, so presets keep {locked.length === 1 ? "it" : "them"}: {locked.map(lockLabel).join(", ")}
          </span>
          <Button onClick={() => clearLocks(layer.id)} title="Unlock every setting of this layer">
            Unlock all
          </Button>
        </div>
      )}
      <div className="preset-grid">
        {presets.map((preset, i) => (
          <div className="preset" key={preset.name} data-current={recipeMatches(recipes[i], layer) || undefined}>
            <button
              type="button"
              className="preset-tile"
              onClick={() => onApply(recipes[i], preset.builtin && !preset.weights ? pretty(preset.name) : preset.name)}
              title={preset.builtin && !preset.weights ? pretty(preset.name) : preset.name}
            >
              <canvas
                ref={(el) => {
                  if (el) canvases.current.set(preset.name, el);
                  else canvases.current.delete(preset.name);
                }}
              />
              <span>{preset.builtin && !preset.weights ? pretty(preset.name) : preset.name}</span>
            </button>
            {!preset.builtin && (
              <button type="button" className="preset-delete" title={`Delete “${preset.name}”`} aria-label={`Delete ${preset.name}`} onClick={() => send({ type: "preset", action: "delete", name: preset.name })}>
                ×
              </button>
            )}
          </div>
        ))}
      </div>
      {naming === null ? (
        <div className="row">
          <Button onClick={() => setNaming("")} title="Save shape, inputs, zoom and output as a preset">
            Save preset
          </Button>
        </div>
      ) : (
        <div className="row">
          <input
            className="text"
            autoFocus
            placeholder="Name this preset"
            value={naming}
            maxLength={40}
            onChange={(e) => setNaming(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") save();
              if (e.key === "Escape") setNaming(null);
              e.stopPropagation();
            }}
          />
          <Button kind="primary" onClick={save}>
            Save
          </Button>
        </div>
      )}
    </div>
  );
}
