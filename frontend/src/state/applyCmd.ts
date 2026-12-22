// Optimistic application of a command to the local document, so edits show before the engine answers.
// Commands whose result only the engine knows (new ids, seeds, weights) are left for its reply.
import { DEFAULT_TRAIN, type Command, type Doc, type Layer, type NetChanges, type NetworkSpec } from "../protocol";
import { applyTextCmd } from "../text/model";
import { withChanges } from "../weights/groups";

function mapLayer(doc: Doc, id: string, fn: (layer: Layer) => Layer): Doc {
  let hit = false;
  const layers = doc.layers.map((layer) => {
    if (layer.id !== id) return layer;
    hit = true;
    return fn(layer);
  });
  return hit ? { ...doc, layers } : doc;
}

/** Copies the page has named are there at once, so they can be dragged off their layers. As the
 * engine does (_duplicate in session.py): what they read of each other they read of the copies. */
function withCopies(doc: Doc, wanted: { id: string; copy?: string; above?: string }[]): Doc {
  const layers = [...doc.layers];
  const made = new Map<string, string>();
  for (const { id, copy, above } of wanted) {
    const source = layers.find((l) => l.id === id);
    const at = layers.findIndex((l) => l.id === (above ?? id));
    if (!copy || !source || at < 0 || layers.some((l) => l.id === copy)) return doc;
    made.set(id, copy);
    // a clip flag left on the bottom layer would clip the copy to it
    layers.splice(at + 1, 0, { ...source, id: copy, name: `${source.name} copy`, clip: source.clip && source !== layers[0] });
  }
  const names = new Set(made.values());
  const read = <T extends { layer?: string | null }>(from: T): T => (from.layer && made.has(from.layer) ? { ...from, layer: made.get(from.layer) } : from);
  return {
    ...doc,
    layers: layers.map((l) => {
      if (!names.has(l.id)) return l;
      const mask = l.mask && read(l.mask);
      if (l.kind !== "cppn") return { ...l, mask };
      return { ...l, mask, net: { ...l.net, image_inputs: l.net.image_inputs.map(read) }, train: l.train && { ...l.train, objectives: l.train.objectives.map(read) } };
    }),
  };
}

function withNetChanges(net: NetworkSpec, { init_groups, ...props }: NetChanges): NetworkSpec {
  const next = { ...net, ...props, ...("init" in props && { init_groups: {} }) }; // a draw sets every group
  return init_groups === undefined ? next : { ...next, init_groups: withChanges(next, init_groups) };
}

export function applyLocal(doc: Doc, cmd: Command): Doc {
  switch (cmd.op) {
    case "set_layer": {
      const { transform, ...rest } = cmd.props;
      return mapLayer(doc, cmd.id, (layer) => ({
        ...layer,
        ...rest,
        ...(layer.kind === "text" && rest.name !== undefined && { named: true }), // renamed: the name stops following the text
        transform: transform ? { ...layer.transform, ...transform } : layer.transform,
      }));
    }
    case "set_train":
      return mapLayer(doc, cmd.id, (l) => (l.kind === "cppn" ? { ...l, train: { ...(l.train ?? DEFAULT_TRAIN), ...cmd.props } } : l));
    case "set_net":
      return mapLayer(doc, cmd.id, (layer) => (layer.kind === "cppn" ? { ...layer, net: withNetChanges(layer.net, cmd.props) } : layer));
    case "set_z":
      return mapLayer(doc, cmd.id, (layer) => (layer.kind === "cppn" ? { ...layer, z: cmd.z } : layer));
    case "set_mask_props": {
      const { transform, ...rest } = cmd.props;
      return mapLayer(doc, cmd.id, (layer) =>
        layer.mask
          ? { ...layer, mask: { ...layer.mask, ...rest, transform: transform ? { ...layer.mask.transform, ...transform } : layer.mask.transform } }
          : layer,
      );
    }
    case "set_mask":
      return cmd.mask === null ? mapLayer(doc, cmd.id, (layer) => ({ ...layer, mask: null })) : doc;
    case "duplicate_layers":
      return withCopies(doc, cmd.copies);
    case "remove_layer":
      return { ...doc, layers: doc.layers.filter((layer) => layer.id !== cmd.id) };
    case "move_layer": {
      const from = doc.layers.findIndex((layer) => layer.id === cmd.id);
      if (from < 0 || cmd.index < 0 || cmd.index >= doc.layers.length) return doc;
      const layers = doc.layers.slice();
      const [moved] = layers.splice(from, 1);
      layers.splice(cmd.index, 0, moved);
      return { ...doc, layers };
    }
    case "set_effect":
      return mapLayer(doc, cmd.id, (layer) => ({
        ...layer,
        effects: layer.effects.map((e) =>
          e.id !== cmd.effect ? e : { ...e, enabled: cmd.props.enabled ?? e.enabled, params: cmd.props.params ? { ...e.params, ...cmd.props.params } : e.params },
        ),
      }));
    case "move_effect":
      return mapLayer(doc, cmd.id, (layer) => {
        const effect = layer.effects.find((e) => e.id === cmd.effect);
        if (!effect || cmd.to < 0 || cmd.to >= layer.effects.length) return layer;
        const effects = layer.effects.filter((e) => e !== effect);
        effects.splice(cmd.to, 0, effect);
        return { ...layer, effects };
      });
    case "remove_effect":
      return mapLayer(doc, cmd.id, (layer) => ({ ...layer, effects: layer.effects.filter((e) => e.id !== cmd.effect) }));
    case "add_text":
    case "set_text":
      return applyTextCmd(doc, cmd);
    case "add_pixels": {
      // a clear layer the size of the canvas, as the engine makes it: the first stroke on it is drawn at once
      if (!cmd.id || doc.layers.some((l) => l.id === cmd.id)) return doc;
      const layer: Layer = {
        id: cmd.id,
        name: `Pixels ${doc.layers.length + 1}`,
        kind: "pixels",
        asset: "",
        visible: true,
        opacity: 1,
        blend: "normal",
        transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 },
        mask: null,
        target: false,
        clip: false,
        effects: [],
        effects_on: true,
      };
      const at = cmd.above ? doc.layers.findIndex((l) => l.id === cmd.above) + 1 : 0;
      const layers = [...doc.layers];
      layers.splice(at > 0 ? at : doc.layers.length, 0, layer);
      return { ...doc, layers };
    }
    case "set_canvas":
      return { ...doc, canvas: { ...doc.canvas, ...cmd.props } };
    case "set_selection":
      return { ...doc, selection: cmd.selection };
    default:
      return doc;
  }
}
