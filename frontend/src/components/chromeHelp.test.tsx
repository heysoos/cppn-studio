// Help on the app's own chrome: the top-bar menus and Export, the panel tabs, the layer name.
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it } from "vitest";
import { setSender, useApp } from "../state/store";
import { cppn, doc, stateMsg } from "../testDocs";
import { PanelTabs } from "./App";
import { LayerTab } from "./LayerTab";
import { TopBar } from "./TopBar";

const named = (html: string, name: string) => new RegExp(`data-help-name="${name}"`).test(html);

describe("help on the chrome", () => {
  beforeEach(() => {
    setSender(() => {});
    useApp.setState({ doc: null, lastSeq: 0, selectedId: null, selectedIds: [], message: null });
    useApp.getState().receive(stateMsg(doc(cppn("a"))));
  });

  it("File, View and Export say what they hold, with their keys", () => {
    const html = renderToStaticMarkup(<TopBar />);
    for (const name of ["File", "View", "Export"]) expect(named(html, name), name).toBe(true);
    expect(html).toMatch(/data-help-name="Export"[^>]*data-help-keys="[^"]*Ctrl\+Alt\+Shift\+S/);
  });

  it("each panel tab has help", () => {
    const html = renderToStaticMarkup(<PanelTabs layer={cppn("a")} shown="network" training={false} setTab={() => {}} />);
    for (const name of ["Network", "Train", "Layer", "Effects"]) expect(named(html, name), name).toBe(true);
  });

  it("the Layer tab's name field has help", () => {
    const html = renderToStaticMarkup(<LayerTab layer={useApp.getState().doc!.layers[0]} />);
    expect(named(html, "Layer name")).toBe(true);
  });
});
