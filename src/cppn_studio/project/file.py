"""The .cppn project file: a zip holding the document, per-layer weights and imported images.

    document.json                    versioned document (deflated)
    weights/<layer_id>.safetensors   one per CPPN layer (stored)
    anchors/<layer_id>.safetensors   a layer's weights from before it was trained, where kept (stored)
    marks/<kind>/<layer_id>.safetensors  its restore points: "preset" and "trained" weights (stored)
    training/<layer_id>.json         where a layer's training left off: step, loss history, optimiser settings,
                                     and the settings changed during its runs (events)
    training/<layer_id>.safetensors  the optimiser's tensors for it (stored)
    assets/<id>.<ext>                only the assets the document references (stored)
    thumb.png                        optional preview
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from PIL import Image

from ..assets.store import AssetStore
from ..document.model import CPPNLayer, Document
from ..document.serialize import doc_from_json, doc_to_json, referenced_assets, validate
from ..net.cppn import CPPNNet, NetRegistry
from ..paint.selection import pictures


class ProjectError(Exception):
    pass


def _pack_training(state: dict) -> tuple[dict, dict]:
    """A layer's training state as (JSON-able settings, tensors by name) for the project file."""
    opt, tensors, plain = state["opt"], {}, {}
    for index, entry in (opt["state"] if opt else {}).items():
        for name, value in entry.items():
            if isinstance(value, torch.Tensor):
                tensors[f"{index}.{name}"] = value.detach().cpu().contiguous()
            else:
                plain.setdefault(str(index), {})[name] = value
    meta = {k: state[k] for k in ("step", "optimizer", "trainable", "history", "keep_every")}
    if state.get("constraint"):
        meta["constraint"] = state["constraint"]
    return {**meta, "events": state.get("events", []), "groups": opt["param_groups"] if opt else None, "plain": plain}, tensors


def _unpack_training(meta: dict, tensors: dict) -> dict:
    entries: dict[int, dict] = {}
    for index, values in meta["plain"].items():
        entries.setdefault(int(index), {}).update(values)
    for key, value in tensors.items():
        index, name = key.split(".", 1)
        entries.setdefault(int(index), {})[name] = value
    # no optimiser kept: a layer set to start fresh, or one that only knows its step count
    opt = {"state": dict(sorted(entries.items())), "param_groups": meta["groups"]} if meta["groups"] is not None else None
    return {"step": int(meta["step"]), "optimizer": meta["optimizer"], "trainable": meta["trainable"], "opt": opt, "history": meta["history"], "keep_every": int(meta["keep_every"]), "events": meta.get("events", []), "constraint": meta.get("constraint")}


def save_project(
    path: Path, doc: Document, nets: NetRegistry, assets: AssetStore, thumb: np.ndarray | None = None, every_image: bool = False
) -> None:
    """Write the project atomically: an existing file at `path` survives any failure untouched.
    `every_image` also keeps the images nothing in the document uses."""
    path = Path(path)
    validate(doc)
    known = set(assets.ids())
    needed = sorted(referenced_assets(doc))
    for asset_id in needed:
        if asset_id not in known:
            raise ProjectError(f"the document references image {asset_id}, which is not in the asset store")
    if every_image:
        needed = sorted(known)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w") as z:
            z.writestr("document.json", doc_to_json(doc, indent=2), compress_type=zipfile.ZIP_DEFLATED)
            for layer in doc.layers:
                if isinstance(layer, CPPNLayer):
                    state = {k: v.detach().cpu().contiguous() for k, v in nets.get(layer).state_dict().items()}
                    z.writestr(f"weights/{layer.id}.safetensors", safetensors.torch.save(state))
                    anchor = nets.anchor(layer)
                    if anchor is not None:
                        z.writestr(f"anchors/{layer.id}.safetensors", safetensors.torch.save({k: v.contiguous() for k, v in anchor.items()}))
                    for kind in ("preset", "trained"):
                        mark = nets.mark(layer, kind)
                        if mark is not None:
                            z.writestr(f"marks/{kind}/{layer.id}.safetensors", safetensors.torch.save({k: v.contiguous() for k, v in mark.items()}))
                    training = nets.training(layer)
                    if training is not None:
                        meta, tensors = _pack_training(training)
                        z.writestr(f"training/{layer.id}.json", json.dumps(meta), compress_type=zipfile.ZIP_DEFLATED)
                        if tensors:
                            z.writestr(f"training/{layer.id}.safetensors", safetensors.torch.save(tensors))
            for asset_id in needed:
                src = assets.path(asset_id)
                z.write(src, f"assets/{asset_id}{src.suffix}")
            if thumb is not None:
                buf = io.BytesIO()
                Image.fromarray(thumb).save(buf, format="PNG")
                z.writestr("thumb.png", buf.getvalue())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_project(path: Path, device, workdir: Path) -> tuple[Document, NetRegistry, AssetStore]:
    """Open a project; its images are extracted into `workdir`."""
    path = Path(path)
    if not path.is_file():
        raise ProjectError(f"project file not found: {path}")
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise ProjectError(f"{path.name} is not a CPPN Studio project file") from e

    with archive as z:
        names = set(z.namelist())
        if "document.json" not in names:
            raise ProjectError(f"{path.name} is not a CPPN Studio project file (no document.json)")
        doc = doc_from_json(z.read("document.json").decode("utf-8"))
        validate(doc)

        assets = AssetStore(workdir)
        for name in names:
            if name.startswith("assets/") and not name.endswith("/"):
                assets.add_bytes(z.read(name), Path(name).suffix, Path(name).stem)  # under the id it was saved as
        known = set(assets.ids())
        if not known.issuperset(pictures(doc.selection)):
            doc.selection = None  # a damaged selection is dropped, not the whole project
        for asset_id in sorted(referenced_assets(doc)):
            if asset_id not in known:
                raise ProjectError(f"{path.name} is missing image {asset_id}, which the document uses")

        nets = NetRegistry(device)
        for layer in doc.layers:
            name = f"weights/{layer.id}.safetensors"
            if isinstance(layer, CPPNLayer) and name in names:
                try:
                    nets.load_state(layer, safetensors.torch.load(z.read(name)))
                except Exception as e:
                    raise ProjectError(f"weights for layer {layer.name!r} do not match its network settings: {e}") from e
            # a CPPN layer without saved weights is rebuilt from its seed on first use
            name = f"anchors/{layer.id}.safetensors"
            if isinstance(layer, CPPNLayer) and name in names:
                try:
                    reference = CPPNNet(layer.net)
                    reference.load_state_dict(safetensors.torch.load(z.read(name)))
                    nets.set_anchor(layer, reference.state_dict())
                except Exception:
                    pass  # an original that no longer fits is simply not kept
            for kind in ("preset", "trained"):
                name = f"marks/{kind}/{layer.id}.safetensors"
                if isinstance(layer, CPPNLayer) and name in names:
                    try:
                        reference = CPPNNet(layer.net)
                        reference.load_state_dict(safetensors.torch.load(z.read(name)))
                        nets.set_mark(layer, kind, reference.state_dict())
                    except Exception:
                        pass  # a restore point that no longer fits is simply not kept
            if isinstance(layer, CPPNLayer) and layer.trained_steps > 0 and f"weights/{layer.id}.safetensors" in names and nets.mark(layer, "trained") is None:
                nets.set_mark(layer, "trained")  # saved before restore points were kept: its weights are where training left them
            name = f"training/{layer.id}.json"
            if isinstance(layer, CPPNLayer) and name in names:
                try:
                    tensors = f"training/{layer.id}.safetensors"
                    nets.set_training(layer, _unpack_training(json.loads(z.read(name)), safetensors.torch.load(z.read(tensors)) if tensors in names else {}))
                except Exception:
                    pass  # training that cannot be read back starts afresh; the picture is unaffected
    return doc, nets, assets
