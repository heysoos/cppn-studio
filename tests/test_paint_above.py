"""A brush stroke or fill on a live layer paints a new layer above it: the UI names that layer, so the
layer and the stroke are one undo step."""

from cppn_studio.app.session import Session


def test_a_pixel_layer_can_be_named_and_painted_in_one_step(device, tmp_path):
    s = Session(device, tmp_path / "work", tmp_path / "home", seed=4)
    base = s.doc.layers[0].id
    s.new_history()
    s.apply({"op": "add_pixels", "above": base, "id": "p1"}, "g1")
    s.apply({"op": "paint", "id": "p1", "on": "layer", "points": [[0.0, 0.0], [0.1, 0.1]], "size": 0.05, "opacity": 1.0, "erase": False, "colour": "#ff0000"}, "g1")
    assert [l.id for l in s.doc.layers] == [base, "p1"]
    assert s.undo()
    assert [l.id for l in s.doc.layers] == [base]
