// Optimistic application of a command to the local document, so edits show before the engine answers.
// Commands whose result only the engine knows (new ids, seeds, weights) are left for its reply.
import { groupLayers, groupOf, insert, isGroup, isLowest, move, moveTo, Order, PASS_THROUGH, remove, ungroup } from "../layers/tree";
import { DEFAULT_TRAIN, type Command, type CopyAsked, type Doc, type Layer, type NetChanges, type NetworkSpec } from "../protocol";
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
function withCopies(doc: Doc, wanted: CopyAsked[]): Doc {
  let next = doc;
  const made = new Map<string, string>();
  for (const { id, copy, above, members } of wanted) {
    const order = new Order(next.layers);
    const source = order.byId.get(id);
    const fresh = new Set(made.values());
    if (!copy || !source || order.byId.has(copy) || !order.byId.has(above ?? id)) return doc;
    const named = new Map(Object.entries({ ...members, [id]: copy }));
    const block = order.block(source).filter((l) => l === source || !fresh.has(l.id)); // a copy already put in this group is not copied along
    if (block.some((l) => !named.has(l.id) || order.byId.has(named.get(l.id)!))) return doc;
    const copies = block.map((l) => ({ ...l, id: named.get(l.id)!, ...(l !== source && { group: named.get(groupOf(l)) }) }));
    const top = copies.pop()!;
    // a clip flag left on the bottom layer would clip the copy to it
    next = insert(next, [{ ...top, name: `${source.name} copy`, clip: source.clip && !isLowest(next.layers, source) }], { above: above ?? id }, copies);
    for (const l of block) made.set(l.id, named.get(l.id)!);
  }
  const names = new Set(made.values());
  const read = <T extends { layer?: string | null }>(from: T): T => (from.layer && made.has(from.layer) ? { ...from, layer: made.get(from.layer) } : from);
  return {
    ...next,
    layers: next.layers.map((l) => {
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

/** What every layer made here starts with. */
const newLayer = (id: string, name: string) => ({
  id,
  name,
  visible: true,
  opacity: 1,
  blend: "normal",
  transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 },
  mask: null,
  target: false,
  clip: false,
  effects: [],
  effects_on: true,
});

/** The name of a new group: the first number no group's name has reached. */
export function groupName(layers: readonly Layer[]): string {
  const numbers = layers.filter(isGroup).map((l) => Number(/^Group (\d+)$/.exec(l.name)?.[1] ?? 0));
  return `Group ${Math.max(0, ...numbers) + 1}`;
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
      return remove(doc, cmd.id);
    case "move_layer":
      return moveTo(doc, cmd.id, cmd.index);
    case "move_layers":
      return move(doc, cmd.ids, cmd);
    case "group": {
      if (!cmd.id || doc.layers.some((l) => l.id === cmd.id)) return doc;
      return groupLayers(doc, cmd.ids, { ...newLayer(cmd.id, cmd.name ?? groupName(doc.layers)), kind: "group", blend: PASS_THROUGH, folded: false }, cmd);
    }
    case "ungroup":
      return ungroup(doc, cmd.id);
    case "fold_group":
      return mapLayer(doc, cmd.id, (layer) => (isGroup(layer) ? { ...layer, folded: cmd.folded } : layer));
    case "place_layers": {
      const { layers, masks = {} } = cmd;
      return {
        ...doc,
        layers: doc.layers.map((l) => {
          const [own, of] = [layers[l.id], masks[l.id]];
          if (!own && !(of && l.mask)) return l;
          return { ...l, transform: own ? { ...l.transform, ...own } : l.transform, mask: of && l.mask ? { ...l.mask, transform: { ...l.mask.transform, ...of } } : l.mask };
        }),
      };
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
      return insert(doc, [{ ...newLayer(cmd.id, `Pixels ${doc.layers.length + 1}`), kind: "pixels", asset: "" }], { above: cmd.above });
    }
    case "set_canvas":
      if (cmd.offset) return doc; // the layers are placed anew with it: shown once the engine has done both
      return { ...doc, canvas: { ...doc.canvas, ...cmd.props } };
    case "set_selection":
      return { ...doc, selection: cmd.selection };
    default:
      return doc;
  }
}
