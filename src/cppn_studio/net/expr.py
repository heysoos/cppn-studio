"""Input expressions: a small formula language for a network's inputs, evaluated on tensors.

Same grammar and the same *total* semantics as the TypeScript version (frontend/src/expr):
no operation can produce NaN or infinity from finite inputs, so a typo can never black out a
layer. The UI paints thumbnails with the TypeScript evaluator; tests/fixtures/expr.json holds
values from it that this module must reproduce.

    expr  -> term (('+'|'-') term)*
    term  -> unary (('*'|'/') unary)*
    unary -> '-' unary | power
    power -> atom ('^' unary)?
    atom  -> number | '(' expr ')' | name ['(' args ')']
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import torch

VARS = ("x", "y", "r", "a", "t", "px", "py")  # t, px, py are accepted but always 0 here
CONSTS = {"pi": math.pi, "e": math.e}
CHANNEL_LIMIT = 1e4
MAX_INPUTS = 8
MAX_NODES = 63  # the UI's compiler allows 63 operations
RANGE_GRID = 24


class ExprError(ValueError):
    def __init__(self, msg: str, pos: int):
        super().__init__(msg)
        self.msg, self.pos = msg, pos


def _safe_div(a, b):
    return a / (b + torch.where(b < 0, -1e-6, 1e-6))


def _safe_pow(a, b):
    return torch.sign(a) * torch.pow(a.abs(), b)


def _smoothstep(e0, e1, x):
    t = _safe_div(x - e0, e1 - e0).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# name -> (arity, function); semantics match frontend/src/expr/optable.ts line for line
OPS: dict[str, tuple[int, object]] = {
    "sin": (1, torch.sin),
    "cos": (1, torch.cos),
    "tanh": (1, lambda v: torch.tanh(v.clamp(-15.0, 15.0))),
    "gauss": (1, lambda v: torch.exp(-v * v)),
    "abs": (1, torch.abs),
    "sqrt": (1, lambda v: torch.sqrt(v.abs())),
    "exp": (1, lambda v: torch.exp(v.clamp(-20.0, 20.0))),
    "log": (1, lambda v: torch.log(v.abs() + 1e-6)),
    "length": (2, torch.hypot),
    "min": (2, torch.minimum),
    "max": (2, torch.maximum),
    "pow": (2, _safe_pow),
    "mix": (3, lambda a, b, k: a + (b - a) * k),
    "smoothstep": (3, _smoothstep),
    "mod": (2, lambda a, b: a - b * torch.floor(_safe_div(a, b))),
    "sign": (1, torch.sign),
    "atan2": (2, torch.atan2),
    "fract": (1, lambda v: v - torch.floor(v)),
    "floor": (1, torch.floor),
    "step": (2, lambda e, x: torch.where(x < e, 0.0, 1.0)),
    "tan": (1, lambda v: torch.tan(v).clamp(-20.0, 20.0)),
    "atan": (1, torch.atan),
    "clamp": (3, lambda x, lo, hi: torch.maximum(torch.minimum(x, torch.maximum(lo, hi)), torch.minimum(lo, hi))),
}
BINARY = {"+": torch.add, "-": torch.sub, "*": torch.mul, "/": _safe_div, "^": _safe_pow}

_NUMBER = re.compile(r"\d*\.?\d*(?:[eE][+-]?\d+)?")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _tokenize(src: str) -> list[tuple[str, object, int]]:
    out, i = [], 0
    while i < len(src):
        c = src[i]
        if c in " \t\n":
            i += 1
        elif c.isdigit() or (c == "." and i + 1 < len(src) and src[i + 1].isdigit()):
            text = _NUMBER.match(src, i).group(0)
            out.append(("num", float(text), i))
            i += len(text)
        elif c.isalpha() or c == "_":
            text = _NAME.match(src, i).group(0)
            out.append(("id", text, i))
            i += len(text)
        elif c in "+-*/^(),":
            out.append(("op", c, i))
            i += 1
        else:
            raise ExprError(f"unexpected “{c}”", i)
    out.append(("end", "", len(src)))
    return out


@lru_cache(maxsize=512)
def parse(src: str) -> tuple:
    """Source -> nested tuples: ("num", v) | ("var", name) | ("neg", a) | ("bin", op, a, b) | ("call", fn, args)."""
    toks, p, nodes = _tokenize(src), 0, 0

    def is_op(v: str) -> bool:
        return toks[p][0] == "op" and toks[p][1] == v

    def unexpected():
        kind, value, pos = toks[p]
        raise ExprError("expression ends early" if kind == "end" else f"unexpected “{value}”", pos)

    def node(*parts) -> tuple:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_NODES:
            raise ExprError("expression too long", 0)
        return parts

    def expr():
        nonlocal p
        a = term()
        while is_op("+") or is_op("-"):
            op = toks[p][1]
            p += 1
            a = node("bin", op, a, term())
        return a

    def term():
        nonlocal p
        a = unary()
        while is_op("*") or is_op("/"):
            op = toks[p][1]
            p += 1
            a = node("bin", op, a, unary())
        return a

    def unary():
        nonlocal p
        if is_op("-"):
            p += 1
            return node("neg", unary())
        return power()

    def power():
        nonlocal p
        a = atom()
        if is_op("^"):
            p += 1
            return node("bin", "^", a, unary())
        return a

    def atom():
        nonlocal p
        kind, value, pos = toks[p]
        if kind == "end":
            raise ExprError("expression ends early", pos)
        if kind == "num":
            p += 1
            return node("num", value)
        if kind == "op":
            if value != "(":
                unexpected()
            p += 1
            inner = expr()
            if not is_op(")"):
                unexpected()
            p += 1
            return inner
        p += 1
        name = value
        if is_op("("):
            p += 1
            if name not in OPS:
                raise ExprError(f"unknown function “{name}”", pos)
            args = []
            if not is_op(")"):
                args.append(expr())
                while is_op(","):
                    p += 1
                    args.append(expr())
            if not is_op(")"):
                unexpected()
            p += 1
            arity = OPS[name][0]
            if len(args) != arity:
                raise ExprError(f"{name} takes {arity} argument{'' if arity == 1 else 's'}, got {len(args)}", pos)
            return node("call", name, tuple(args))
        if name in CONSTS:
            return node("num", CONSTS[name])
        if name in VARS:
            return node("var", name)
        if name in OPS:
            raise ExprError(f"{name} needs arguments", pos)
        raise ExprError(f"unknown variable “{name}”", pos)

    ast = expr()
    if toks[p][0] != "end":
        unexpected()
    return ast


def check(src: str) -> str | None:
    """None if the expression is valid, else what is wrong with it."""
    try:
        parse(src)
    except ExprError as e:
        return e.msg
    return None


@lru_cache(maxsize=512)
def _names(src: str) -> frozenset[str]:
    """The variables an expression reads."""

    def walk(ast: tuple):
        if ast[0] == "var":
            yield ast[1]
        for part in ast[1:]:
            for a in part if ast[0] == "call" and isinstance(part, tuple) else (part,):
                if isinstance(a, tuple):
                    yield from walk(a)

    return frozenset(walk(parse(src)))


def _eval(ast: tuple, v: dict[str, torch.Tensor]) -> torch.Tensor:
    kind = ast[0]
    if kind == "num":
        return torch.full_like(v["x"], ast[1])
    if kind == "var":
        return v[ast[1]]
    if kind == "neg":
        return -_eval(ast[1], v)
    if kind == "bin":
        return BINARY[ast[1]](_eval(ast[2], v), _eval(ast[3], v))
    return OPS[ast[1]][1](*[_eval(a, v) for a in ast[2]])


def evaluate(src: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The expression over points (x, y): always finite, clamped to +-CHANNEL_LIMIT."""
    ast = parse(src)
    named, variables = _names(src), {"x": x, "y": y}
    if "r" in named:
        variables["r"] = torch.hypot(x, y)
    if "a" in named:
        variables["a"] = torch.atan2(y, x)
    if named & {"t", "px", "py"}:
        variables["t"] = variables["px"] = variables["py"] = torch.zeros_like(x)
    out = _eval(ast, variables)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).clamp(-CHANNEL_LIMIT, CHANNEL_LIMIT)


@lru_cache(maxsize=512)
def value_range(src: str) -> tuple[float, float]:
    """(mid, half) of the expression over the unit square, for mapping it to [-1, 1].

    Sampled on a 24 x 24 grid including the edges but never the exact centre, so 1/x and log(r)
    are measured next to their singularity rather than on it."""
    axis = torch.linspace(-1.0, 1.0, RANGE_GRID, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    values = evaluate(src, x, y)
    lo, hi = float(values.min()), float(values.max())
    return (lo + hi) / 2.0, max((hi - lo) / 2.0, 1e-6)
