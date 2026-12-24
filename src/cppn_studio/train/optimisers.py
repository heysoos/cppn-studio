"""The optimisers a run can use (TrainSpec.optimizer). To add one: a class or a builder, and an entry in
OPTIMISERS; its settings are TrainSpec fields that `tune` puts into the parameter groups.

adam, sgd  torch's own.
muon       each step of a hidden matrix is made (nearly) orthogonal, so it moves as far in every direction
           instead of mostly along the strongest few (Jordan et al. 2024). Everything else takes Adam steps.
madam      weights are multiplied, not added to (Bernstein et al. 2020): none changes sign, a zero stays zero.
           Biases and what sets the waves take Adam steps.
langevin   steps scaled as Adam's, plus noise: the run wanders among pictures that fit the goals."""

from __future__ import annotations

import math

import torch

BETA2 = 0.999
EPS = 1e-8
MUON_ITERATIONS = 5
MUON_MIN_SIDE = 4  # a matrix with a smaller side has too few directions to even out
MADAM_RATE = 10.0  # a weight changes by this times the learning rate, as a share of itself: Adam-like at the usual spreads
MADAM_ROOM = 4.0  # weights stay within this many times their layer's largest original one
MADAM_FLOOR = 1e-6  # and, unless zero, above this share of it: a weight that shrank can grow back
MAX_RATIO = 3.0  # madam, langevin: no weight steps by more than this many times its usual gradient
NOISE = 0.04  # langevin: noise a step at temperature 1 and NOISE_LR, as a share of the original spread
NOISE_LR = 2e-3
MAX_NOISE = 0.5

# What sets the network's waves (Fourier features, SIREN's first layer, an mfn's filters): small changes
# there shake the whole picture, so it gets no noise and is never multiplied.
WAVES = ("first.", "filters.", "proj.", "amp", "freq", "phase", "waves")


def _orthogonal(g: torch.Tensor) -> torch.Tensor:
    """About the nearest matrix to `g` with equal singular values (Newton-Schulz), its entries of size 1
    on average, as an Adam step's are."""
    x = g if g.shape[0] <= g.shape[1] else g.T
    x = x / (x.norm() + 1e-12)
    for _ in range(MUON_ITERATIONS):
        s = x @ x.T
        y = s @ x
        x = torch.addmm(3.4445 * x - 4.7750 * y, s, y, alpha=2.0315)
    x = x * (math.sqrt(x.numel()) / (x.norm() + 1e-12))
    return x if g.shape[0] <= g.shape[1] else x.T


class Mixed(torch.optim.Optimizer):
    """Muon, Madam and Langevin: a rule for each parameter, so one run can mix them with Adam."""

    def __init__(self, groups, rules: dict[int, str], lr: float):
        super().__init__(groups, {"lr": lr, "momentum": 0.95, "temperature": 0.0})
        self.rules = rules  # id(parameter) -> "adam" | "muon" | "madam" | "langevin" | "still" (langevin without noise)
        self.reference: dict[int, tuple[float, float]] = {}  # id(parameter) -> its original spread and largest value
        self._noise: torch.Generator | None = None

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            by_rule: dict[str, list[torch.Tensor]] = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_rule.setdefault(self.rules[id(p)], []).append(p)
            for rule, params in by_rule.items():
                if rule == "muon":
                    self._muon(params, group)
                else:
                    self._scaled(rule, params, group)

    def _muon(self, params, group) -> None:
        for p in params:
            state = self.state[p]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(p)
            m = state["momentum"].mul_(group["momentum"]).add_(p.grad)
            p.add_(_orthogonal(p.grad.add(m, alpha=group["momentum"])), alpha=-group["lr"])

    def _scaled(self, rule: str, params, group) -> None:
        """The rules that divide each gradient by its usual size."""
        lr, grads = group["lr"], [p.grad for p in params]
        for p in params:
            state = self.state[p]
            if "square" not in state:
                state["step"], state["square"] = 0, torch.zeros_like(p)
                if rule == "adam":
                    state["mean"] = torch.zeros_like(p)
                if rule == "langevin":  # drawn once a run: the same run again wanders elsewhere
                    state["seed"] = int(torch.randint(2**31, (1,)))
            state["step"] += 1
        states = [self.state[p] for p in params]
        squares = [s["square"] for s in states]
        torch._foreach_mul_(squares, BETA2)
        torch._foreach_addcmul_(squares, grads, grads, 1 - BETA2)
        usual = torch._foreach_sqrt(squares)
        torch._foreach_div_(usual, [math.sqrt(1 - BETA2 ** s["step"]) for s in states])
        torch._foreach_add_(usual, EPS)
        if rule == "adam":
            means = [s["mean"] for s in states]
            torch._foreach_lerp_(means, grads, 0.1)
            torch._foreach_addcdiv_(params, means, usual, [-lr / (1 - 0.9 ** s["step"]) for s in states])
            return
        moves = torch._foreach_div(grads, usual)
        torch._foreach_clamp_min_(moves, -MAX_RATIO)
        torch._foreach_clamp_max_(moves, MAX_RATIO)
        if rule == "madam":
            signs, sizes = torch._foreach_sign(params), torch._foreach_abs(params)
            torch._foreach_mul_(moves, signs)
            torch._foreach_mul_(moves, -MADAM_RATE * lr)
            torch._foreach_exp_(moves)
            torch._foreach_mul_(sizes, moves)
            tops = [MADAM_ROOM * self.reference[id(p)][1] for p in params]
            torch._foreach_clamp_max_(sizes, tops)
            torch._foreach_clamp_min_(sizes, [MADAM_FLOOR * t for t in tops])
            torch._foreach_mul_(sizes, signs)
            torch._foreach_copy_(params, sizes)
            return
        noise = min(MAX_NOISE, NOISE * group["temperature"] * math.sqrt(lr / NOISE_LR)) if rule == "langevin" else 0.0
        if noise > 0:
            # each step shrinks the weights by as much as the noise widens them: their spread holds
            torch._foreach_mul_(params, math.sqrt(1 - noise * noise))
        torch._foreach_add_(params, moves, alpha=-lr)
        if noise > 0:
            if self._noise is None:
                self._noise = torch.Generator(params[0].device)
            for p, s in zip(params, states):  # seeded by the step, so a run that carries on needs nothing more kept
                spread = self.reference[id(p)][0]
                self._noise.manual_seed(s["seed"] + s["step"])
                p.add_(torch.randn(p.shape, generator=self._noise, device=p.device, dtype=p.dtype), alpha=noise * spread)


def _rules(kind: str, net) -> dict[int, str]:
    rules = {}
    for name, p in net.named_parameters():
        waves = name.startswith(WAVES)
        if kind == "muon":
            rule = "muon" if name.startswith("hidden.") and p.dim() == 2 and min(p.shape) >= MUON_MIN_SIDE else "adam"
        elif kind == "madam":
            rule = "madam" if p.dim() == 2 and not waves else "adam"
        else:
            rule = "still" if waves else "langevin"
        rules[id(p)] = rule
    return rules


OPTIMISERS = ("adam", "sgd", "muon", "madam", "langevin")


def build(spec, net, params, fused: dict) -> torch.optim.Optimizer:
    """The optimiser spec.optimizer names, over `params` (tensors or groups of them)."""
    if spec.optimizer == "adam":
        return torch.optim.Adam(params, lr=spec.lr, **fused)
    if spec.optimizer == "sgd":
        return torch.optim.SGD(params, lr=spec.lr)
    return Mixed(params, _rules(spec.optimizer, net), spec.lr)


def tune(opt: torch.optim.Optimizer, spec) -> None:
    """The settings that can change during a run, put where the next step reads them."""
    for group in opt.param_groups:
        if spec.optimizer == "adam":
            group["betas"] = (spec.adam_momentum, BETA2)
        elif spec.optimizer == "sgd":
            group["momentum"] = spec.sgd_momentum
        else:
            group["momentum"], group["temperature"] = spec.muon_momentum, spec.temperature


def refer(opt: torch.optim.Optimizer, net, original: dict[str, torch.Tensor]) -> None:
    """Tell a rule that needs it how large each parameter was in the layer's original."""
    if not isinstance(opt, Mixed):
        return
    for name, p in net.named_parameters():
        w = original[name].float()
        spread = float(w.std()) if w.numel() > 1 else float(w.abs().max())
        opt.reference[id(p)] = (spread, float(w.abs().max()))
