// The layer row's right-click menu: Delete layer is last, after a line, as in Photoshop's menus.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { cppn } from "../testDocs";
import { RowMenu } from "./LayersPanel";

describe("the layer row menu", () => {
  it("puts Delete layer last, after a separator", () => {
    const html = renderToStaticMarkup(<RowMenu layer={cppn("a")} index={1} at={{ x: 0, y: 0 }} onClose={() => {}} />);
    const items = [...html.matchAll(/role="(menuitem|separator)"[^>]*>([^<]*)/g)].map((m) => (m[1] === "separator" ? "—" : m[2]));
    expect(items.slice(-2)).toEqual(["—", "Delete layer"]);
    expect(items.filter((i) => i === "Delete layer")).toHaveLength(1);
  });
});
