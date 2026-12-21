// Help is two lines at most and says what a control is for; how to use it (drag, Shift,
// right-click, Alt-click) is on the help bar's keys line (docs/ui-style.md, rule 4).
import { describe, expect, it } from "vitest";
import { ALL_SETTINGS } from "./settings/registry";
import type { SettingSpec } from "./settings/spec";
import { clickKeys, dragKeys } from "./kit/help";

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

// Keys are written as `code` (key caps in the help bar), never "(B)"; every part of the help bar
// starts with a capital: the name, the help, and each part of the keys line (docs/ui-style.md, rule 28).
/** The arguments of a call whose "(" is at `at`, split at its top-level commas. */
function argsAt(text: string, at: number): string[] {
  const out: string[] = [];
  let depth = 0;
  let quote: string | null = null;
  let cur = "";
  for (let i = at + 1; i < text.length; i++) {
    const c = text[i];
    cur += c;
    if (quote) {
      if (c === "\\") cur += text[++i];
      else if (c === quote) quote = null;
    } else if (c === '"' || c === "'" || c === "`") quote = c;
    else if ("([{".includes(c)) depth++;
    else if (")]}".includes(c)) {
      if (depth-- === 0) return [...out, cur.slice(0, -1).trim()];
    } else if (c === "," && depth === 0) {
      out.push(cur.slice(0, -1).trim());
      cur = "";
    }
  }
  return out;
}
/** The string literals in a piece of code (template literals with their ${} left in). */
const stringsIn = (code: string) => [...code.replace(/[=!]==?\s*(["'`])(?:\\.|(?!\1).)*\1/g, "").matchAll(/"((?:\\.|[^"\\])*)"|`((?:\\.|[^`\\])*)`/g)].map((m) => (m[1] ?? m[2]).replaceAll("\\`", "`"));

const keysLines = Object.entries(SOURCES).flatMap(([file, text]) => [
  ...[...text.matchAll(/helpAttrs\(/g)].flatMap((m) => stringsIn(argsAt(text, m.index! + m[0].length - 1)[2] ?? "").map((k) => [file, k] as const)),
  ...[...text.matchAll(/\bkeys=\{?(["`])(?:\\.|(?!\1).)*\1/g)].flatMap((m) => stringsIn(m[0]).map((k) => [file, k] as const)),
  ...[...text.matchAll(/^(?:export )?const (?:(?:\w+_)?KEYS|DEFAULT_COLOURS_KEY) = ([^;]*);/gms)].flatMap((m) => stringsIn(m[1]).map((k) => [file, k] as const)),
]);
const names = Object.entries(SOURCES).flatMap(([file, text]) => [...text.matchAll(/helpAttrs\(\s*"((?:\\.|[^"\\])*)"/g)].map((m) => [file, m[1]] as const));
const OLD_KEY = / \((?:(?:(?:Ctrl|Shift|Alt)\+)+[A-Z0-9]|[A-Z]|Esc|Enter|Delete|Tab|Space|Backspace)\)/;
const BARE_KEY = /\b(?:Ctrl|Shift|Alt|Esc|Enter|Tab)\b/;
const outsideCaps = (s: string) => s.split("`").filter((_, i) => i % 2 === 0).join(" ");

describe("help bar text", () => {
  it("is found", () => {
    expect(keysLines.length).toBeGreaterThan(60);
    expect(names.length).toBeGreaterThan(60);
  });

  it('never writes a key as "(B)"', () => {
    const old = Object.entries(SOURCES).flatMap(([file, text]) => text.split("\n").flatMap((line, i) => (OLD_KEY.test(line) && !/^\s*(?:\/\/|\*|\/\*)/.test(line) ? [`${file}:${i + 1}: ${line.trim()}`] : [])));
    expect(old.join("\n")).toBe("");
  });

  it("marks every key as `code`, so it shows as a key cap", () => {
    const bare = [...specs, ...literals, ...keysLines].filter(([, s]) => BARE_KEY.test(outsideCaps(s))).map(([where, s]) => `${where}: ${s}`);
    expect(bare.join("\n")).toBe("");
  });

  it("starts the name, the help and each part of the keys line with a capital", () => {
    const lower = (s: string) => /^[a-z]/.test(s.replace(/^\$\{[^}]*\}/, "A"));
    const bad = [
      ...names.filter(([, n]) => lower(n)),
      ...[...specs, ...literals].filter(([, h]) => lower(h)),
      ...keysLines.flatMap(([where, k]) => k.split(" · ").filter(lower).map((part) => [where, part] as const)),
    ].map(([where, s]) => `${where}: ${s}`);
    expect(bad.join("\n")).toBe("");
  });

  it("the kit's own keys lines follow the same rule", () => {
    for (const line of [dragKeys({ reset: true, lock: true, restarts: true }), clickKeys({ reset: true, restarts: true })]) {
      expect(line.split(" · ").filter((part) => /^[a-z]/.test(part))).toEqual([]);
      expect(BARE_KEY.test(outsideCaps(line))).toBe(false);
    }
  });
});
