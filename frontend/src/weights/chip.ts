// What the weights chip says: the run's state while one is going or paused (as the Layers row's
// badge says it), else where the weights stand.
import type { WeightsStatus } from "./view";

export type ChipStatus = WeightsStatus | "paused";

const NAMES: Record<ChipStatus, string> = { seed: "Seed", preset: "Preset", trained: "Trained", edited: "Edited", training: "Training", paused: "Paused" };

/** `run` is this layer's run, or null when another layer's or none; `trainedSteps` the layer's own count. */
export function chipState(weights: WeightsStatus, run: { status: string; step: number } | null, trainedSteps: number): { status: ChipStatus; name: string; steps: number } {
  const status: ChipStatus = run?.status === "running" ? "training" : run?.status === "paused" ? "paused" : weights;
  const steps = status === "training" || status === "paused" ? run!.step : trainedSteps;
  return { status, name: NAMES[status], steps };
}
