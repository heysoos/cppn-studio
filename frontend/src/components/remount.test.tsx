// Coming back to a section shows what it showed when you left: the goal chart and the weights
// were fetched again on every mount, so they were missing (and the panel shorter) until the engine
// answered, about half a second to a second on the CPU.
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it } from "vitest";
import { useApp } from "../state/store";
import { GoalChart, rememberChart } from "./GoalChart";
import { rememberWeights, useWeights } from "../weights/useWeights";
import type { Objective } from "../protocol";
import type { WeightsView } from "../weights/view";

const doc = { canvas: { width_px: 800, height_px: 600 }, layers: [{ id: "L", kind: "cppn" }] } as never;
const goal = { id: "g1", kind: "image" } as Objective;

// a server render reads the store's first state
beforeEach(() => Object.assign(useApp.getInitialState(), { doc, renderKeys: {}, maskKeys: {}, anchors: {} }));

describe("returning to a section", () => {
  it("draws the goal chart it last had at once", () => {
    expect(renderToStaticMarkup(<GoalChart layerId="L" objective={goal} onChange={() => {}} />)).not.toContain("goal-chart-plot");
    rememberChart("L", "g1", { type: "histogram", of: "brightness", target: [1, 2, 1], layer: [1, 1, 1] });
    expect(renderToStaticMarkup(<GoalChart layerId="L" objective={goal} onChange={() => {}} />)).toContain("goal-chart-plot");
  });

  it("has the weights it last had at once", () => {
    function Probe() {
      return <i>{useWeights("L")?.status ?? "none"}</i>;
    }
    expect(renderToStaticMarkup(<Probe />)).toContain("none");
    rememberWeights("L", false, { status: "trained" } as WeightsView);
    expect(renderToStaticMarkup(<Probe />)).toContain("trained");
  });
});
