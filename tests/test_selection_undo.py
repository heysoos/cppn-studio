"""The marquee selection is part of the document: each new, added, subtracted, dropped or inverted
selection is an undo step, as in Photoshop, so Undo and Redo step through selection changes."""

import json

import pytest

from cppn_studio.app.session import CommandError, Session
from cppn_studio.document.serialize import doc_from_json, doc_to_json

LEFT = {"shape": "rect", "box": [-1.0, -1.0, 0.0, 1.0]}
WITH_HOLE = {**LEFT, "more": [{"shape": "ellipse", "box": [-0.5, -0.5, -0.2, 0.5], "op": "subtract"}]}


@pytest.fixture
def session(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    s.new_history()
    return s


def test_a_new_document_has_no_selection(session):
    assert session.doc.selection is None
    assert session.state()["doc"]["selection"] is None


def test_each_selection_change_is_an_undo_step_with_its_label(session):
    session.apply({"op": "set_selection", "selection": LEFT, "label": "New selection"})
    session.apply({"op": "set_selection", "selection": WITH_HOLE, "label": "Subtract from selection"})
    session.apply({"op": "set_selection", "selection": None, "label": "Deselect"})
    assert session.doc.selection is None
    assert session.state()["undo"]["undoLabel"] == "Deselect"
    session.undo()
    assert session.doc.selection == WITH_HOLE
    assert session.state()["undo"]["undoLabel"] == "Subtract from selection"
    assert session.state()["undo"]["redoLabel"] == "Deselect"
    session.undo()
    assert session.doc.selection == LEFT
    session.undo()
    assert session.doc.selection is None
    session.redo()
    session.redo()
    assert session.doc.selection == WITH_HOLE


def test_selection_changes_and_layer_edits_undo_in_the_order_they_were_made(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_selection", "selection": LEFT, "label": "New selection"})
    session.apply({"op": "set_layer", "id": layer, "props": {"opacity": 0.5}})
    session.apply({"op": "set_selection", "selection": {**LEFT, "invert": True}, "label": "Invert selection"})
    session.undo()
    assert session.doc.selection == LEFT and session.doc.layers[0].opacity == 0.5
    session.undo()
    assert session.doc.selection == LEFT and session.doc.layers[0].opacity == 1.0
    session.undo()
    assert session.doc.selection is None


def test_a_gesture_of_selection_moves_is_one_step(session):
    session.apply({"op": "set_selection", "selection": LEFT, "label": "New selection"})
    for dx in (0.1, 0.2, 0.3):
        box = [-1.0 + dx, -1.0, dx, 1.0]
        session.apply({"op": "set_selection", "selection": {"shape": "rect", "box": box}, "label": "Move selection"}, gesture="nudge")
    session.undo()
    assert session.doc.selection == LEFT


def test_the_same_selection_again_is_no_step(session):
    session.apply({"op": "set_selection", "selection": LEFT})
    session.apply({"op": "set_selection", "selection": LEFT})
    session.undo()
    assert session.doc.selection is None and not session.state()["undo"]["canUndo"]


def test_a_bad_selection_is_refused(session):
    with pytest.raises(CommandError):
        session.apply({"op": "set_selection", "selection": {"shape": "star", "box": [0, 0, 1, 1]}})
    with pytest.raises(CommandError):
        session.apply({"op": "set_selection", "selection": LEFT, "label": 3})


def test_documents_round_trip_the_selection_and_read_old_ones_without(session):
    session.apply({"op": "set_selection", "selection": WITH_HOLE})
    assert doc_from_json(doc_to_json(session.doc)).selection == WITH_HOLE
    data = json.loads(doc_to_json(session.doc))
    del data["selection"]
    assert doc_from_json(json.dumps(data)).selection is None
    data["selection"] = {"shape": "star"}  # a damaged one is dropped, not the whole document
    assert doc_from_json(json.dumps(data)).selection is None


def test_the_history_says_which_steps_change_the_selection(session):
    layer = session.doc.layers[0].id
    session.apply({"op": "set_layer", "id": layer, "props": {"opacity": 0.5}})
    session.apply({"op": "set_selection", "selection": LEFT})
    session.apply({"op": "set_layer", "id": layer, "props": {"opacity": 0.4}})
    session.apply({"op": "set_layer", "id": layer, "props": {"opacity": 0.3}}, "drag")
    session.apply({"op": "set_selection", "selection": None}, "drag")  # it goes along with a layer, in one step
    assert [bool(row.get("selects")) for row in session.history()[0]] == [False, False, True, False, True]
