import json
import math
from pathlib import Path

import pytest
import torch

from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.factory import random_document
from cppn_studio.net import expr

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "expr.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["src"])
def test_values_and_ranges_match_the_typescript_evaluator(case):
    points = torch.tensor(FIXTURE["points"], dtype=torch.float64)
    got = expr.evaluate(case["src"], points[:, 0], points[:, 1]).tolist()
    for value, want in zip(got, case["values"]):
        assert value == pytest.approx(want, rel=1e-6, abs=1e-6), case["src"]  # the UI keeps constants as 32-bit floats
    if "t + px" in case["src"]:
        return  # the website samples time and pointer positions for the range; here they are always 0
    mid, half = expr.value_range(case["src"])
    assert mid == pytest.approx(case["mid"], rel=1e-6, abs=1e-6) and half == pytest.approx(case["half"], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("case", FIXTURE["errors"], ids=lambda c: repr(c["src"]))
def test_the_same_expressions_are_refused_with_the_same_message(case):
    assert expr.check(case["src"]) == case["msg"]


def test_results_are_always_finite(device):
    x = torch.tensor([0.0, 1e-30, -1e30, 1e30, float("inf")], device=device)
    for src in ("1/x", "log(x)", "exp(x*x)", "pow(x, -3)", "tan(x)", "x/x", "mod(x, 0)"):
        assert torch.isfinite(expr.evaluate(src, x, x)).all(), src


def test_a_very_long_expression_is_refused():
    assert expr.check(" + ".join(["x"] * 40)) == "expression too long"
    assert expr.check(" + ".join(["x"] * 30)) is None


def test_documents_from_before_expressions_load_as_the_same_inputs():
    data = json.loads(doc_to_json(random_document(60, 40, 1, seed=1, preset="tiny")))
    net = data["layers"][0]["net"]
    del net["inputs"], net["normalize_inputs"]
    net.update(use_x=True, use_y=False, use_r=True, warps=[{"source": "x", "fn": "sin", "frequency": 2.5}, {"source": "r", "fn": "abs", "frequency": 1.0}, {"source": "y", "fn": "cos", "frequency": 3.0}])
    data["schema"] = 2
    spec = doc_from_json(json.dumps(data)).layers[0].net
    assert spec.inputs == ["x", "r", "sin(2.5*x)", "abs(r)", "cos(3*y)"] and spec.normalize_inputs is False
    x = torch.tensor([0.3, -0.8])
    assert expr.evaluate("sin(2.5*x)", x, x).tolist() == pytest.approx([math.sin(0.75), math.sin(-2.0)])
