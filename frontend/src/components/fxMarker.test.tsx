// The fx marker in the layer list: click turns a layer's effects on or off, right-click resets them to on.
import { describe, expect, it } from "vitest";
import type { Command, Layer } from "../protocol";
import { renderToStaticMarkup } from "react-dom/server";
import { AllEffectsSwitch } from "../effects/EffectsTab";
import { fxMarkerProps } from "./LayersPanel";

const event = () => ({ preventDefault: () => {}, stopPropagation: () => {} }) as never;

describe("the fx marker", () => {
  it("toggles on click and resets to on with a right-click", () => {
    const sent: Command[] = [];
    const off = { id: "a", effects_on: false } as Layer;
    const props = fxMarkerProps(off, (c) => sent.push(c));
    props.onClick!(event());
    props.onContextMenu!(event());
    expect(sent).toEqual([
      { op: "set_layer", id: "a", props: { effects_on: true } },
      { op: "set_layer", id: "a", props: { effects_on: true } },
    ]);
    const on = fxMarkerProps({ id: "a", effects_on: true } as Layer, (c) => sent.push(c));
    on.onClick!(event());
    expect(sent[2]).toEqual({ op: "set_layer", id: "a", props: { effects_on: false } });
  });

  it("explains itself in the help bar, right-click included", () => {
    const props = fxMarkerProps({ id: "a", effects_on: true } as Layer, () => {}) as Record<string, unknown>;
    expect(props["data-help"]).toBeTruthy();
    expect(String(props["data-help-keys"])).toMatch(/right-click/i);
    expect(props.title).toBeUndefined();
  });
});

describe("the switch for all of a layer's effects in the Effects tab", () => {
  const layer = (effects_on: boolean) => ({ id: "a", effects_on, effects: [{ id: "1", kind: "blur", enabled: true, params: {} }, { id: "2", kind: "blur", enabled: false, params: {} }] }) as unknown as Layer;

  it("says how many steps are on, or that all are off", () => {
    const on = renderToStaticMarkup(<AllEffectsSwitch layer={layer(true)} />);
    expect(on).toContain("1 of 2 on");
    expect(on).toContain('aria-pressed="true"');
    const off = renderToStaticMarkup(<AllEffectsSwitch layer={layer(false)} />);
    expect(off).toContain("All off");
    expect(off).toContain('aria-pressed="false"');
  });

  it("is not there without effects", () => {
    expect(renderToStaticMarkup(<AllEffectsSwitch layer={{ ...layer(true), effects: [] }} />)).toBe("");
  });
});
