// The offscreen runner keeps its textures and framebuffer for each picture size: a redraw of a
// small picture allocates nothing.
import { describe, expect, it } from "vitest";
import type { Effect, EffectSpec, Region } from "../protocol";
import { runEffectsOn } from "./offscreen";
import { EffectRunner } from "./runner";

const blur: EffectSpec = {
  kind: "blur", label: "Blur", group: "Blur", help: "Softens the picture.", training: "exact", training_note: "",
  local: false, picture: "split", reach: { param: "radius", factor: 3 },
  params: [{ name: "radius", kind: "amount", label: "Radius", help: "", default: 0.01, min: 0, max: 0.1, choices: [], unit: "size" }],
  passes: ["a", "b"], icon: "<svg/>", example: false,
};

/** A stand-in WebGL2 context: every call does nothing and is counted; shaders compile. */
function fakeGl() {
  const calls: Record<string, number> = {};
  let ids = 0;
  const gl = new Proxy({} as Record<string, unknown>, {
    get(_, name: string) {
      if (/^[A-Z0-9_]+$/.test(name)) return name.length;
      return (...args: unknown[]) => {
        calls[name] = (calls[name] ?? 0) + 1;
        if (name === "getExtension") return null;
        if (name === "getShaderParameter") return true;
        if (name === "getProgramParameter") return args[1] === "ACTIVE_UNIFORMS".length ? 0 : true;
        if (name === "isContextLost") return false;
        if (name.startsWith("create")) return { id: ++ids };
        return undefined;
      };
    },
  });
  return { gl: gl as unknown as WebGL2RenderingContext, calls };
}

describe("runEffectsOn", () => {
  const region = { x0: -1, y0: -1, x1: 1, y1: 1, width: 4, height: 4 } as Region;
  const stack: Effect[] = [{ id: "b", kind: "blur", enabled: true, params: {} }];
  const pixels = () => new Uint8ClampedArray(4 * 4 * 4).fill(200);

  it("allocates nothing on a second picture of the same size", () => {
    const { gl, calls } = fakeGl();
    const off = { gl, runner: new EffectRunner(gl), buffers: new Map() };
    runEffectsOn(off, pixels(), 4, 4, stack, region, { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 2, { blur });
    const made = { ...calls };
    runEffectsOn(off, pixels(), 4, 4, stack, region, { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 2, { blur });
    expect(calls.createTexture).toBe(made.createTexture);
    expect(calls.createFramebuffer).toBe(made.createFramebuffer);
    expect(calls.deleteTexture ?? 0).toBe(made.deleteTexture ?? 0);
    expect(calls.readPixels).toBe(2);
  });

  it("keeps the buffers of a few sizes only", () => {
    const { gl, calls } = fakeGl();
    const off = { gl, runner: new EffectRunner(gl), buffers: new Map() };
    for (let w = 1; w <= 20; w++) runEffectsOn(off, new Uint8ClampedArray(w * 4), w, 1, stack, { ...region, width: w, height: 1 }, { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 }, 2, { blur });
    expect(off.buffers.size).toBeLessThanOrEqual(8);
    expect(calls.deleteFramebuffer).toBeGreaterThan(0);
  });
});
