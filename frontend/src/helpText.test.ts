// Help is two lines at most and says what a control is for; how to use it (drag, Shift,
// right-click, Alt-click) is on the help bar's keys line (docs/ui-style.md, rule 4).
import { describe, expect, it } from "vitest";
import { ALL_SETTINGS } from "./settings/registry";
import type { SettingSpec } from "./settings/spec";

export const HELP_MAX = 120;
const GESTURES = /right-click|shift for fine|shift-drag|alt-click|drag to change|drag up or down/i;

const SOURCES = import.meta.glob(["./**/*.{ts,tsx}", "!./**/*.test.{ts,tsx}"], { query: "?raw", import: "default", eager: true }) as Record<string, string>;
// help: "…", help="…", help={`…`}, helpAttrs(name, "…")
const LITERAL = /(help:\s*|help=\{?|helpAttrs\([^,()]+,\s*)(["`])((?:\\.|(?!\2).)*)\2/g;

const specs = Object.entries(ALL_SETTINGS).flatMap(([group, all]) =>
  Object.entries(all).flatMap(([key, spec]) => {
    const s = spec as SettingSpec;
    const options = s.kind === "choice" ? s.options.filter((o) => o.help).map((o) => [`${group}.${key}.${o.value}`, o.help!] as const) : [];
    return [[`${group}.${key}`, s.help] as const, ...options];
  }),
);
const literals = Object.entries(SOURCES).flatMap(([file, text]) => [...text.matchAll(LITERAL)].map((m) => [file, m[3]] as const));

describe("help text", () => {
  it("is found", () => {
    expect(specs.length).toBeGreaterThan(40);
    expect(literals.length).toBeGreaterThan(20);
  });

  it(`is at most ${HELP_MAX} characters`, () => {
    const long = [...specs, ...literals].filter(([, help]) => help.length > HELP_MAX).map(([where, help]) => `${where} (${help.length}): ${help}`);
    expect(long).toEqual([]);
  });

  // Text that stays on screen reports something live; how-to sentences go in help (docs/ui-style.md, rule 17).
  it("is never a hint paragraph on screen", () => {
    const hints = Object.entries(SOURCES).flatMap(([file, text]) => text.split("\n").flatMap((line, i) => (/className="[^"]*\b(hint|legend-hint)\b/.test(line) ? [`${file}:${i + 1}`] : [])));
    expect(hints).toEqual([]);
  });

  it("leaves the gestures to the keys line", () => {
    const told = [...specs, ...literals].filter(([, help]) => GESTURES.test(help)).map(([where, help]) => `${where}: ${help}`);
    expect(told).toEqual([]);
  });
});
