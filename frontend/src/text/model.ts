// Text layers in the UI's copy of the document: their defaults, their names, and the local
// (optimistic) side of add_text and set_text. The engine's twin is text/ops.py.
import { insert } from "../layers/tree";
import type { Command, Doc, Layer, TextLayer, TextProps } from "../protocol";

export const TEXT_DEFAULTS: TextProps = {
  text: "",
  font: "Arial",
  style: "Regular",
  size: 48,
  leading: null,
  tracking: 0,
  kerning: true,
  align: "left",
  color: "#000000", // theme-ok: a layer's default ink, part of the document
  stroke_color: "#ffffff", // theme-ok: a layer's default stroke, part of the document
  stroke_width: 0,
  stroke_position: "outside",
  hscale: 1,
  vscale: 1,
  baseline: 0,
  caps: false,
  bold: false,
  italic: false,
  underline: false,
  script: "none",
  box: null,
};
const NAME_LENGTH = 32;

export const isText = (layer: Layer | null | undefined): layer is TextLayer => !!layer && layer.kind === "text";

/** A text layer's name: its first line that is not blank, shortened (as the engine names it). */
export function textName(text: string): string {
  const line = text.split(/\r\n|\r|\n/).map((l) => l.trim()).find((l) => l) ?? "";
  if (!line) return "Text";
  const cs = Array.from(line);
  return cs.length <= NAME_LENGTH ? line : cs.slice(0, NAME_LENGTH - 1).join("").trimEnd() + "…";
}

function withProps(layer: TextLayer, props: Partial<TextProps>): TextLayer {
  const next = { ...layer, ...props };
  return next.named ? next : { ...next, name: textName(next.text) };
}

/** add_text and set_text on the local document. An add without an id waits for the engine. */
export function applyTextCmd(doc: Doc, cmd: Extract<Command, { op: "add_text" | "set_text" }>): Doc {
  if (cmd.op === "add_text") {
    if (!cmd.id || doc.layers.some((l) => l.id === cmd.id)) return doc;
    const layer = withProps(
      {
        ...TEXT_DEFAULTS,
        id: cmd.id,
        name: "Text",
        named: false,
        kind: "text",
        visible: true,
        opacity: 1,
        blend: "normal",
        transform: { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1, ...cmd.transform },
        mask: null,
        target: false,
        clip: false,
        effects: [],
        effects_on: true,
      },
      cmd.props,
    );
    return insert(doc, [layer], { above: cmd.above });
  }
  let hit = false;
  const layers = doc.layers.map((l) => {
    if (l.id !== cmd.id || !isText(l)) return l;
    hit = true;
    return withProps(l, cmd.props);
  });
  return hit ? { ...doc, layers } : doc;
}

let counter = 0;
/** An id for a text layer made here, so the edits that follow can name it before the engine answers. */
export function newTextId(): string {
  counter += 1;
  return `text-${Date.now().toString(36)}-${counter}-${Math.floor(Math.random() * 1e6).toString(36)}`;
}
