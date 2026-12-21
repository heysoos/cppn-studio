"""Settings that were in the file format but did nothing: gone, and old files that carry them still open."""

import dataclasses

import pytest

from cppn_studio.document.model import Objective, TrainSpec
from cppn_studio.document.serialize import OBJECTIVE_KINDS, train_spec
from test_settings_validation import session  # noqa: F401  (fixture)

RETIRED_TRAIN = {"freeze_fraction": 0.2, "scope": "composite", "snapshot_every": 100}
RETIRED_GOAL = {"prompt": "a cat", "z_batch": 4, "novelty": 0.5}


def test_the_settings_are_gone():
    assert not set(RETIRED_TRAIN) & {f.name for f in dataclasses.fields(TrainSpec)}
    assert not set(RETIRED_GOAL) & {f.name for f in dataclasses.fields(Objective)}
    assert "text" not in OBJECTIVE_KINDS


def test_an_old_file_with_them_opens_without_them():
    spec = train_spec({**RETIRED_TRAIN, "objectives": [
        {"id": "a", "kind": "spectral", "spectrum": "slope", **RETIRED_GOAL},
        {"id": "t", "kind": "text", **RETIRED_GOAL},
    ]})
    assert [o.id for o in spec.objectives] == ["a"]  # the text goal never trained anything


@pytest.mark.parametrize("props", [{k: v} for k, v in RETIRED_TRAIN.items()], ids=list(RETIRED_TRAIN))
def test_set_train_refuses_them(session, props):  # noqa: F811
    from cppn_studio.app.session import CommandError

    with pytest.raises(CommandError):
        session.apply({"op": "set_train", "id": session.doc.layers[0].id, "props": props})
