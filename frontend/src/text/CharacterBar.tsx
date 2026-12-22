// The character bar: over the canvas while the Type tool is picked or text is being typed. It
// changes the text layer being edited (or the selected one); with none, the next new text.
import { useRef } from "react";
import type { TextProps } from "../protocol";
import { selectedLayer, useApp } from "../state/store";
import { Section } from "../components/controls";
import type { TextLayer } from "../protocol";
import { charValues, CharControls, ResetCharButton, useDefaultValues } from "./CharControls";
import { tryText } from "./preview";
import { isText } from "./model";
import { resetText, setText, useTextEdit } from "./session";
import { TypeIcon } from "../components/icons";
import { typeInto } from "./session";
import { helpAttrs } from "../kit/help";
import { convertHelp, convertLabel, convertText } from "./convert";

export function CharacterBar() {
  const tool = useApp((s) => s.tool);
  const editingId = useTextEdit((s) => s.editing?.id);
  const defaults = useTextEdit((s) => s.defaults);
  const setDefaults = useTextEdit((s) => s.setDefaults);
  const fallback = useDefaultValues(defaults);
  const layer = useApp((s) => {
    const l = editingId ? s.doc?.layers.find((x) => x.id === editingId) : selectedLayer(s);
    return isText(l) ? l : null;
  });
  // a colour picked for the next new text and cancelled leaves its defaults as they were: still following the paint colour
  const began = useRef<{ gesture: string; defaults: typeof defaults; shown: typeof fallback } | null>(null);
  if (tool !== "text" && !editingId) return null;
  const change = (props: Partial<TextProps>, gesture?: string) => {
    if (layer) return setText(layer.id, props, gesture);
    if (gesture && began.current?.gesture !== gesture) began.current = { gesture, defaults, shown: fallback };
    const { defaults: before, shown } = (gesture && began.current) || { defaults: null, shown: null };
    const back = shown && (Object.keys(props) as (keyof typeof shown)[]).every((k) => props[k] === shown[k]);
    if (back) useTextEdit.setState({ defaults: before });
    else setDefaults(props);
  };
  return (
    <div className="brush-bar char-bar" aria-label="Character">
      <CharControls bar of={layer?.id} values={layer ? charValues(layer) : fallback} onChange={change} onTry={layer ? (p) => tryText(layer.id, p) : undefined} onReset={() => resetText(layer?.id ?? null)} />
    </div>
  );
}

/** The Type section of the Layer tab, for a text layer. */
export function TextSettings({ layer }: { layer: TextLayer }) {
  return (
    <Section title="Type" help="The text's font and settings. Type on the canvas with the Type tool, `T`, or double-click the text." actions={<ResetCharButton onReset={() => resetText(layer.id)} />}>
      <CharControls of={layer.id} values={charValues(layer)} onChange={(props, gesture) => setText(layer.id, props, gesture)} onTry={(p) => tryText(layer.id, p)} />
      <div className="row">
        <button type="button" className="button" onClick={() => convertText(layer)} {...helpAttrs(convertLabel(layer), convertHelp(layer), "Also on the layer's right-click menu")}>
          {convertLabel(layer)}
        </button>
      </div>
    </Section>
  );
}

/** A text layer's picture in the Layers list: a T. Double-click to type into it. */
export function TextThumb({ layer }: { layer: TextLayer }) {
  return (
    <span
      className="layer-thumb text-thumb"
      role="img"
      aria-label="Text layer"
      onDoubleClick={(e) => {
        e.stopPropagation();
        typeInto(layer);
      }}
      {...helpAttrs("Text", "A text layer.", "Double-click to edit the text")}
    >
      <TypeIcon />
    </span>
  );
}
