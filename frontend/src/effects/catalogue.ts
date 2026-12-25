// An effect's settings, as the engine describes them, turned into the UI's setting specs.
import type { Effect, EffectParam, EffectSpec } from "../protocol";
import { amount, choice, flag, type AmountSpec, type SettingSpec } from "../settings/spec";

/** How a number reads: a size as a percentage of the canvas's short side, an angle or a turn in degrees. */
function shownAs(p: EffectParam): Partial<AmountSpec> {
  if (p.unit === "size") return { displayScale: 100, suffix: "%", digits: 2 };
  if (p.unit === "angle" || p.unit === "turn") return { displayScale: 180 / Math.PI, suffix: "°", digits: 0 };
  return {};
}

/** What a param has while it is not set: its default, or the value of the param it is `like`. */
export function paramDefault(params: EffectParam[], p: EffectParam, set: Effect["params"]): Effect["params"][string] {
  const other = p.like && params.find((q) => q.name === p.like);
  return other ? paramValue(params, other, set) : p.default;
}

/** A param's value. The twin of the engine's effects/base.py `value_of`. */
export function paramValue(params: EffectParam[], p: EffectParam, set: Effect["params"]): Effect["params"][string] {
  return set[p.name] ?? paramDefault(params, p, set);
}

/** Whether a param counts, for the choice it leans on. */
export function paramShown(params: EffectParam[], p: EffectParam, set: Effect["params"]): boolean {
  const choice = p.when && params.find((q) => q.name === p.when![0]);
  return !choice || p.when![1].includes(paramValue(params, choice, set) as string);
}

/** One setting's spec; null for colours and points, which the Effects tab draws with controls of their own. */
export function settingFor(p: EffectParam): SettingSpec | null {
  switch (p.kind) {
    case "amount":
      return amount({ label: p.label, help: p.help, min: p.min ?? 0, max: p.max ?? 1, default: p.default as number, ...(p.step ? { step: p.step, ...(p.step >= 1 ? { digits: 0 } : {}) } : {}), ...shownAs(p) });
    case "choice":
      return choice({ label: p.label, help: p.help, default: p.default as string, options: p.choices.map((c) => ({ value: c, label: c })) });
    case "flag":
      return flag({ label: p.label, help: p.help, default: p.default as boolean });
    default:
      return null;
  }
}

/** The effect's amount, choice and flag settings in order; colours and points are drawn by their own controls. */
export function settingsFor(spec: EffectSpec): SettingSpec[] {
  return spec.params.flatMap((p) => settingFor(p) ?? []);
}

/** Whether training reads the whole grid because an effect it goes through looks at neighbouring pixels.
 *  Warps (Mirror, Twirl) do not count while no such effect comes before them: training asks the network
 *  straight at the places they read from. Mirrors trainer.needs_grid in the engine. */
export function needsGrid(layer: { effects?: { kind: string; enabled: boolean }[]; effects_on?: boolean; train?: { through_effects: boolean } | null }, catalogue: Record<string, EffectSpec>): boolean {
  if (!layer.effects_on || layer.train?.through_effects === false) return false;
  const used = (layer.effects ?? []).flatMap((e) => (e.enabled && catalogue[e.kind] && catalogue[e.kind].training !== "skip" ? [catalogue[e.kind]] : []));
  let blocked = false;
  for (const s of used) {
    if (s.warp && !blocked) continue;
    if (!s.local) blocked = true;
  }
  return blocked;
}
