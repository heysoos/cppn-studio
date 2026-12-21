"""Network presets: trained ones (with weights), the built-in shapes, and the user's (home/presets.json)."""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

import torch

from ..document.model import NetworkSpec
from ..net.cppn import CPPNNet
from ..net.presets import PRESETS

WEBSITE_FILE = Path(__file__).parent.parent / "net" / "website_presets.json"  # made by frontend/scripts/make-website-presets.ts


@functools.lru_cache(maxsize=1)
def _website() -> dict[str, dict]:
    try:
        return {p["name"]: p for p in json.loads(WEBSITE_FILE.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return {}


@functools.lru_cache(maxsize=64)
def _website_weights(name: str) -> dict[str, torch.Tensor] | None:
    preset = _website().get(name)
    if preset is None:
        return None
    shapes = CPPNNet(NetworkSpec(**preset["net"])).state_dict()
    return {key: torch.tensor(flat, dtype=torch.float32).reshape(shapes[key].shape) for key, flat in preset["weights"].items()}

# What a preset remembers. Not the seed (a preset is a recipe, not a picture) and not image
# inputs (they point at images of one project).
PRESET_FIELDS = (
    "widths", "activation", "activations", "first_omega0", "hidden_omega0", "fourier", "fourier_dim", "fourier_scale", "fourier_mode",
    "inputs", "normalize_inputs", "coord_scale", "z_dim", "z_scale", "output", "alpha", "gradient", "gradient_loop", "gradient_space",
)  # fmt: skip
MAX_USER_PRESETS = 60


class PresetError(ValueError):
    pass


class PresetStore:
    def __init__(self, home: Path):
        self.path = Path(home) / "presets.json"

    def _user(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [p for p in data if isinstance(p, dict) and isinstance(p.get("name"), str) and isinstance(p.get("net"), dict)]

    def list(self) -> list[dict]:
        website = [{"name": p["name"], "builtin": True, "net": p["net"], "z": p["z"], "weights": True} for p in _website().values()]
        builtin = [{"name": name, "builtin": True, "net": {"widths": widths}} for name, widths in PRESETS.items()]
        return website + builtin + [{"name": p["name"], "builtin": False, "net": p["net"]} for p in self._user()]

    def weights(self, name: str) -> dict[str, torch.Tensor] | None:
        """The weights a preset carries (CPU tensors by state-dict key), or None when it is only a recipe."""
        return _website_weights(name)

    def _write(self, presets: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(presets, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def save(self, name: str, spec: NetworkSpec) -> None:
        name = " ".join(str(name).split())[:40]
        if not name:
            raise PresetError("give the preset a name")
        if name in PRESETS or name in _website():
            raise PresetError(f"“{name}” is a built-in preset; choose another name")
        full = dataclasses.asdict(spec)
        net = {k: full[k] for k in PRESET_FIELDS}
        presets = [p for p in self._user() if p["name"] != name] + [{"name": name, "net": net}]
        if len(presets) > MAX_USER_PRESETS:
            raise PresetError(f"there is room for {MAX_USER_PRESETS} saved presets; delete one first")
        self._write(presets)

    def delete(self, name: str) -> None:
        self._write([p for p in self._user() if p["name"] != name])
