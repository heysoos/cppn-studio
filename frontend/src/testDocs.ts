import type { CPPNLayer, Doc, Layer, StateMessage, Transform } from "./protocol";

// Builders shared by the UI logic tests.
export const T0: Transform = { tx: 0, ty: 0, rotation: 0, scale_x: 1, scale_y: 1 };

export function cppn(id: string, extra: Partial<CPPNLayer> = {}): CPPNLayer {
  return {
    train: null,
    trained_steps: 0,
    target: false,
    clip: false,
    effects: [],
    effects_on: true,
    id,
    name: id,
    kind: "cppn",
    visible: true,
    opacity: 1,
    blend: "normal",
    transform: { ...T0 },
    mask: null,
    z: [0, 0, 0, 0],
    net: {
      widths: [32, 16],
      activations: [],
      activation: "tanh",
      first_omega0: 30,
      hidden_omega0: 30,
      fourier: false,
      fourier_dim: 128,
      fourier_scale: 3,
      fourier_mode: "classic",
      inputs: ["x", "y", "r"],
      normalize_inputs: false,
      image_inputs: [],
      coord_scale: 2,
      z_dim: 4,
      z_scale: 1,
      output: "rgb",
      alpha: false,
      gradient_loop: false,
      gradient_space: "rgb",
      gradient: [
        [0, "black"],
        [1, "white"],
      ],
      seed: 1,
    },
    ...extra,
  };
}

export function doc(...layers: Layer[]): Doc {
  return { canvas: { width_px: 3000, height_px: 2000, dpi: 300, background: null }, layers };
}

export function stateMsg(d: Doc, extra: Partial<StateMessage> = {}): StateMessage {
  return {
    type: "state",
    doc: d,
    renderKeys: Object.fromEntries(d.layers.map((l) => [l.id, `k-${l.id}`])),
    maskKeys: Object.fromEntries(d.layers.map((l) => [l.id, null])),
    undo: { canUndo: false, canRedo: false, undoLabel: null, redoLabel: null },
    project: { path: null, name: "Untitled", dirty: false },
    ...extra,
  };
}
