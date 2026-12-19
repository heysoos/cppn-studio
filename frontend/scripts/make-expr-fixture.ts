// Writes tests/fixtures/expr.json: values of sample expressions from the TypeScript evaluator,
// which the engine's Python port (src/cppn_studio/net/expr.py) must reproduce.
//   npx vite-node scripts/make-expr-fixture.ts
import { writeFileSync } from "node:fs";
import { compile } from "../src/expr/compile";
import { evalProgram, makeVars } from "../src/expr/eval-js";
import { parse } from "../src/expr/parser";
import { measureRange } from "../src/expr/range";

const EXPRESSIONS = [
  "x", "y", "r", "a", "-x", "x + y*2 - 3", "x^2", "-x^2", "2^-x", "(x + 1)*(y - 1)", "1/x", "x/y", "pi*x + e",
  "sin(3*x)", "cos(y*pi)", "tanh(4*x)", "gauss(2*r)", "abs(x)", "sqrt(x)", "exp(3*y)", "log(r)", "length(x, y)", "min(x, y)",
  "max(x, 0.2)", "pow(x, 0.5)", "pow(x, -1)", "mix(x, y, 0.3)", "smoothstep(-0.5, 0.5, x)", "smoothstep(0.5, 0.5, x)",
  "mod(x, 0.3)", "mod(x, y)", "sign(x)", "atan2(y, x)", "fract(3*x)", "floor(4*y)", "step(0.1, x)", "tan(2*x)", "atan(5*x)",
  "clamp(x, 0.5, -0.5)", "sin(6*a) * r", "log(x)/sqrt(y)", "exp(100*x)", "1/(x - x)", "t + px + py + x",
];
const POINTS: [number, number][] = [[0.3, -0.7], [-0.25, 0.5], [0, 0], [1, 1], [-1, 0.001], [0.5, 0], [0, -0.4], [-0.9, -0.9]];

const cases = EXPRESSIONS.map((src) => {
  const ast = parse(src);
  const prog = compile(ast);
  const range = measureRange(prog, ast);
  return { src, values: POINTS.map(([x, y]) => evalProgram(prog, makeVars(x, y))), mid: range.mid, half: range.half };
});
const errors = ["", "sin(", "x +", "foo", "sin(x, y)", "bar(x)", "x $ y", "sin", "(x", "x y"].map((src) => {
  try {
    parse(src);
    return { src, msg: null };
  } catch (e) {
    return { src, msg: (e as { msg: string }).msg };
  }
});
writeFileSync(new URL("../../tests/fixtures/expr.json", import.meta.url), JSON.stringify({ points: POINTS, cases, errors }, null, 1));
console.log(`wrote ${cases.length} cases, ${errors.length} errors`);
