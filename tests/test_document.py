import pytest

from cppn_studio.document.model import (
    BLEND_MODE_NAMES,
    Canvas,
    CPPNLayer,
    Document,
    Effect,
    ImageInputSpec,
    ImageLayer,
    Mask,
    NetworkSpec,
    Transform,
    new_id,
)
from cppn_studio.document.serialize import (
    DocumentError,
    ProjectVersionError,
    doc_from_json,
    doc_to_json,
    referenced_assets,
    validate,
)


def _cppn(**net_fields) -> CPPNLayer:
    net = NetworkSpec(widths=[32, 16], z_dim=4, **net_fields)
    return CPPNLayer(id=new_id(), name="a", net=net, z=[0.0, 0.1, 0.2, 0.3])


def _doc() -> Document:
    return Document(canvas=Canvas(100, 50), layers=[_cppn()])


def _doc_with_cppn_and_image_and_mask() -> Document:
    cppn = _cppn(
        inputs=["x", "y", "sin(3*x)"],
        normalize_inputs=True,
        image_inputs=[ImageInputSpec(asset="in1", gain=0.5)],
        output="mono",
        gradient=[(0.0, "#000000"), (0.5, "#ff8800"), (1.0, "#ffffff")],
    )
    cppn.mask = Mask(asset="m1", transform=Transform(tx=0.25, rotation=0.5), invert=True, channel="luma")
    cppn.transform = Transform(tx=0.1, ty=-0.2, rotation=1.0, scale=1.5)
    cppn.effects = [Effect(id="fx-1", kind="hue_saturation", params={"hue": 30.0, "saturation": 0.0})]
    cppn.blend = "screen"
    cppn.opacity = 0.6
    image = ImageLayer(id=new_id(), name="photo", asset="img1", visible=False)
    return Document(canvas=Canvas(300, 200, dpi=150.0, background="#102030"), layers=[cppn, image])


def test_json_roundtrip_is_lossless():
    doc = _doc_with_cppn_and_image_and_mask()
    assert doc_from_json(doc_to_json(doc)) == doc


def test_schema_newer_than_supported_is_rejected():
    text = doc_to_json(_doc())
    assert '"schema": 7' in text
    with pytest.raises(ProjectVersionError):
        doc_from_json(text.replace('"schema": 7', '"schema": 99'))


def test_defaults_are_not_shared_between_instances():
    a, b = NetworkSpec(), NetworkSpec()
    a.widths.append(1)
    assert b.widths == [512, 128, 64, 32, 16, 16, 3]


def test_new_ids_are_distinct_twelve_hex_chars():
    a, b = new_id(), new_id()
    assert a != b and len(a) == 12 and int(a, 16) >= 0


def test_blend_mode_names_are_the_seventeen_from_the_design():
    assert len(BLEND_MODE_NAMES) == 17 and len(set(BLEND_MODE_NAMES)) == 17
    assert BLEND_MODE_NAMES[0] == "normal" and "luminosity" in BLEND_MODE_NAMES


@pytest.mark.parametrize(
    "mutate, word",
    [
        (lambda d: setattr(d.layers[0].net, "widths", []), "widths"),
        (lambda d: setattr(d.layers[0].net, "widths", [32, 0]), "widths"),
        (lambda d: setattr(d.layers[0].net, "inputs", []), "input"),
        (lambda d: setattr(d.layers[0].net, "inputs", ["x"] * 9), "input"),
        (lambda d: setattr(d.layers[0].net, "inputs", ["x", "sin("]), "input 2"),
        (lambda d: setattr(d.layers[0].transform, "scale", 0.0), "scale"),
        (lambda d: setattr(d.layers[0].net, "coord_scale", -1.0), "coord_scale"),
        (lambda d: setattr(d.layers[0], "opacity", 1.5), "opacity"),
        (lambda d: setattr(d.layers[0], "blend", "sparkle"), "blend"),
        (lambda d: setattr(d.layers[0], "z", [0.0]), "z"),
        (lambda d: setattr(d.layers[0].net, "z_dim", 0), "z_dim"),
        (lambda d: setattr(d.canvas, "width_px", 0), "canvas"),
        (lambda d: setattr(d.layers[0].net, "activation", "relu"), "activation"),
        (lambda d: setattr(d.layers[0].net, "output", "cmyk"), "output"),
        (lambda d: setattr(d.layers[0].net, "gradient", [(0.0, "#000000")]), "gradient"),
        (lambda d: setattr(d.layers[0].net, "gradient", [(0.0, "#000000"), (1.0, "red")]), "gradient"),
        (lambda d: setattr(d.canvas, "background", "#12345"), "background"),
        (lambda d: setattr(d.layers[0].net, "inputs", ["x", "q + 1"]), "unknown variable"),
        (lambda d: setattr(d.layers[0], "mask", Mask(asset="m", transform=Transform(scale=0.0))), "scale"),
        (lambda d: setattr(d.layers[0], "mask", Mask(asset="m", transform=Transform(), channel="red")), "channel"),
        (lambda d: d.layers.append(d.layers[0]), "id"),
    ],
)
def test_validate_rejects(mutate, word):
    doc = _doc()
    mutate(doc)
    with pytest.raises(DocumentError, match=word):
        validate(doc)


def test_validate_rejects_fourier_with_sine():
    doc = _doc()
    doc.layers[0].net.activation = "sine"
    doc.layers[0].net.fourier = True
    with pytest.raises(DocumentError, match="fourier"):
        validate(doc)


def test_validate_error_names_the_layer():
    doc = _doc()
    doc.layers[0].name = "Portrait"
    doc.layers[0].opacity = -0.1
    with pytest.raises(DocumentError, match="Portrait"):
        validate(doc)


def test_validate_accepts_a_good_document_and_an_empty_one():
    validate(_doc_with_cppn_and_image_and_mask())
    validate(Document(canvas=Canvas(100, 50), layers=[]))


def test_referenced_assets_covers_layers_masks_and_inputs():
    assert referenced_assets(_doc_with_cppn_and_image_and_mask()) == {"in1", "m1", "img1"}


@pytest.mark.parametrize(
    "mutate, word",
    [
        (lambda d: (setattr(d.layers[0].net, "activation", "sine"), setattr(d.layers[0].net, "hidden_omega0", 0.0)), "omega"),
        (lambda d: (setattr(d.layers[0].net, "activation", "sine"), setattr(d.layers[0].net, "first_omega0", -1.0)), "omega"),
        (lambda d: setattr(d.layers[0].transform, "scale", float("nan")), "scale"),
        (lambda d: setattr(d.layers[0].transform, "tx", float("inf")), "transform"),
        (lambda d: setattr(d.canvas, "dpi", float("nan")), "dpi"),
        (lambda d: setattr(d.layers[0].net, "widths", [8, 2.5]), "widths"),
        (lambda d: setattr(d.layers[0], "z", [0.0, float("nan"), 0.0, 0.0]), "z"),
        (lambda d: setattr(d.layers[0].net, "coord_scale", float("inf")), "coord_scale"),
        (lambda d: setattr(d.layers[0].net, "z_scale", float("nan")), "z_scale"),
        (lambda d: (setattr(d.layers[0].net, "fourier", True), setattr(d.layers[0].net, "fourier_scale", float("nan"))), "fourier"),
    ],
)
def test_validate_rejects_values_that_would_crash_or_poison_a_render(mutate, word):
    doc = _doc()
    mutate(doc)
    with pytest.raises(DocumentError, match=word):
        validate(doc)


def test_validate_takes_the_mfn_activation_and_refuses_it_with_fourier():
    doc = _doc()
    doc.layers[0].net.activation = "mfn"
    validate(doc)
    doc.layers[0].net.fourier = True
    with pytest.raises(DocumentError, match="fourier"):
        validate(doc)
    doc.layers[0].net.fourier = False
    doc.layers[0].net.first_omega0 = 0.0
    with pytest.raises(DocumentError, match="omega"):
        validate(doc)


def test_an_old_file_without_first_omega0_keeps_30():
    import json

    data = json.loads(doc_to_json(_doc()))
    data["layers"][0]["net"].pop("first_omega0")
    assert doc_from_json(json.dumps(data)).layers[0].net.first_omega0 == 30.0
