// Every entry in + Goal's Other row has its picture: a missing one left the menu unable to open.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { OTHER_GOALS, REGULARISER_GOALS } from "../settings/objectives";
import type { RegulariserKind } from "../protocol";
import { OTHER_ICONS, REGULARISER_ICONS } from "./TrainTab";

describe("+ Goal's other goals", () => {
  it("each have an icon", () => {
    expect(OTHER_ICONS.length).toBe(OTHER_GOALS.length);
    for (const Icon of OTHER_ICONS) expect(renderToStaticMarkup(<Icon />)).toContain("<svg");
  });

  it("so do the regularisers, each its own", () => {
    const drawn = REGULARISER_GOALS.map((g) => {
      const Icon = REGULARISER_ICONS[g.make().kind as RegulariserKind];
      return renderToStaticMarkup(<Icon />);
    });
    for (const svg of drawn) expect(svg).toContain("<svg");
    expect(new Set(drawn).size).toBe(6);
  });
});
