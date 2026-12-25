import pytest
import torch

from cppn_studio.document.model import CPPNLayer, ImageInputSpec, NetworkSpec, new_id
from cppn_studio.net.cppn import (
    NetRegistry,
    build_network,
    n_inputs,
    out_channels,
    seeded_z,
    shape_signature,
)
from cppn_studio.net.presets import PRESETS

SMALL = dict(widths=[32, 16, 8], z_dim=4)


def _run(spec, device, n=500):
    net = build_network(spec, device)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, n_inputs(spec), generator=g).to(device)
    z = torch.tensor(seeded_z(spec.seed, spec.z_dim), device=device)
    with torch.no_grad():
        return net(x, z)


def test_n_inputs_counts_expressions_and_images():
    spec = NetworkSpec(inputs=["x", "y", "abs(x)", "cos(2*r)"], image_inputs=[ImageInputSpec(asset="a")])
    assert n_inputs(spec) == 4 + 1


@pytest.mark.parametrize("output, alpha, c", [("rgb", False, 3), ("hsv", False, 3), ("mono", False, 1), ("rgb", True, 4), ("oklab", True, 4), ("evenlab", True, 4), ("mono", True, 2)])
def test_output_shape_and_range(device, output, alpha, c):
    spec = NetworkSpec(**SMALL, output=output, alpha=alpha)
    assert out_channels(spec) == c
    out = _run(spec, device)
    assert out.shape == (500, c) and out.dtype == torch.float32
    if output in ("rgb", "mono"):
        assert out.min() >= 0 and out.max() <= 1
    else:  # hue is unbounded, OKLab's a and b run -1..1
        assert out[:, -1:].min() >= 0 and out[:, -1:].max() <= 1 and out.abs().max() < 50


def test_same_seed_same_image_different_seed_differs(device):
    a = _run(NetworkSpec(**SMALL, seed=7), device)
    b = _run(NetworkSpec(**SMALL, seed=7), device)
    c = _run(NetworkSpec(**SMALL, seed=8), device)
    assert torch.equal(a, b) and not torch.allclose(a, c)


def test_seeded_z_is_deterministic_and_sized():
    assert seeded_z(3, 16) == seeded_z(3, 16) and len(seeded_z(3, 16)) == 16
    assert seeded_z(3, 16) != seeded_z(4, 16)


def test_z_changes_the_output(device):
    spec = NetworkSpec(**SMALL)
    net = build_network(spec, device)
    x = torch.randn(50, 3, generator=torch.Generator().manual_seed(0)).to(device)
    with torch.no_grad():
        a = net(x, torch.zeros(4, device=device))
        b = net(x, torch.ones(4, device=device))
    assert not torch.allclose(a, b)


def test_tanh_init_distributions():
    net = build_network(NetworkSpec(widths=[512, 128, 8], z_dim=16), "cpu")
    assert net.inp.weight.shape == (512, 3) and net.inp.bias is None
    assert net.inp.weight.abs().max() <= 1.0
    assert net.inp.weight.std().item() == pytest.approx(1 / 3**0.5, abs=0.05)
    assert net.zin.weight.shape == (512, 16) and net.zin.bias is None
    assert net.zin.weight.abs().max() <= 0.25
    assert len(net.hidden) == 2
    assert net.hidden[0].weight.std().item() == pytest.approx(1.0, abs=0.05)
    assert net.hidden[0].bias.abs().max() <= 1 / 512**0.5
    assert net.readout.weight.shape == (3, 8) and net.readout.bias is None


def test_tanh_forward_has_no_activation_before_the_first_hidden_layer():
    spec = NetworkSpec(widths=[16, 8], z_dim=4, z_scale=2.0)
    net = build_network(spec, "cpu")
    x = torch.randn(10, 3, generator=torch.Generator().manual_seed(1))
    z = torch.tensor([0.1, -0.2, 0.3, 0.4])
    u = x @ net.inp.weight.T + (2.0 * z) @ net.zin.weight.T
    u = torch.tanh(u @ net.hidden[0].weight.T + net.hidden[0].bias)
    expected = torch.sigmoid(u @ net.readout.weight.T)
    with torch.no_grad():
        assert torch.allclose(net(x, z), expected, atol=1e-6)


def test_sine_init_bounds_and_forward():
    spec = NetworkSpec(widths=[64, 64], z_dim=4, activation="sine", first_omega0=20.0, hidden_omega0=30.0)
    net = build_network(spec, "cpu")
    fan_in = n_inputs(spec) + 4
    assert net.first.weight.shape == (64, fan_in)
    assert net.first.weight.abs().max() <= 1 / fan_in and net.first.bias.abs().max() <= 1 / fan_in
    bound = (6 / 64) ** 0.5 / 30.0
    assert net.hidden[0].weight.abs().max() <= bound and net.hidden[0].bias.abs().max() <= bound
    assert net.readout.bias is not None
    x = torch.randn(10, 3, generator=torch.Generator().manual_seed(1))
    z = torch.tensor([0.1, -0.2, 0.3, 0.4])
    h = torch.cat([x, z.expand(10, 4)], dim=1)
    h = torch.sin(20.0 * (h @ net.first.weight.T + net.first.bias))
    h = torch.sin(30.0 * (h @ net.hidden[0].weight.T + net.hidden[0].bias))
    expected = torch.sigmoid(h @ net.readout.weight.T + net.readout.bias)
    with torch.no_grad():
        assert torch.allclose(net(x, z), expected, atol=1e-5)


def test_fourier_path_runs_and_differs(device):
    a = _run(NetworkSpec(**SMALL), device)
    spec = NetworkSpec(**SMALL, fourier=True, fourier_dim=16, fourier_scale=3.0)
    b = _run(spec, device)
    assert b.shape == a.shape and not torch.allclose(a, b)
    net = build_network(spec, "cpu")
    assert net.proj.weight.shape == (16, 3) and net.inp.weight.shape == (32, 32)
    assert net.amp.shape == (2, 16) and net.freq.shape == (2, 16) and net.phase.shape == (2, 16)
    assert net.amp.requires_grad and net.freq.requires_grad and net.phase.requires_grad
    assert net.inp.weight.abs().max() <= 1 / 32**0.5


def test_single_width_has_no_hidden_layers():
    net = build_network(NetworkSpec(widths=[16], z_dim=4), "cpu")
    assert len(net.hidden) == 0
    with torch.no_grad():
        assert net(torch.zeros(5, 3), torch.zeros(4)).shape == (5, 3)


def test_shape_signature_tracks_shape_fields_only():
    base = NetworkSpec(**SMALL)
    assert shape_signature(base) == shape_signature(NetworkSpec(**SMALL, coord_scale=5.0, z_scale=3.0))
    assert shape_signature(base) != shape_signature(NetworkSpec(**SMALL, seed=1))
    assert shape_signature(base) != shape_signature(NetworkSpec(widths=[32, 16], z_dim=4))
    assert shape_signature(base) != shape_signature(NetworkSpec(**SMALL, output="rgb", alpha=True))
    assert shape_signature(base) != shape_signature(NetworkSpec(**SMALL, inputs=["x", "y"]))


def test_registry_builds_once_rebuilds_on_shape_change_and_restores_state(device):
    reg = NetRegistry(device)
    spec = NetworkSpec(**SMALL, seed=5)
    layer = CPPNLayer(id=new_id(), name="a", net=spec, z=seeded_z(5, 4))
    first = reg.get(layer)
    assert reg.get(layer) is first

    x = torch.randn(20, 3, generator=torch.Generator().manual_seed(0)).to(device)
    z = torch.tensor(layer.z, device=device)
    with torch.no_grad():
        first.readout.weight.add_(0.5)
        trained = first(x, z)
    state = {k: v.clone() for k, v in reg.state(layer.id).items()}

    layer.net.widths = [32, 16]
    rebuilt = reg.get(layer)
    assert rebuilt is not first and len(rebuilt.hidden) == 1

    layer.net.widths = [32, 16, 8]
    reg.load_state(layer, state)
    with torch.no_grad():
        assert torch.equal(reg.get(layer)(x, z), trained)

    reg.drop(layer.id)
    with torch.no_grad():
        assert not torch.equal(reg.get(layer)(x, z), trained)


def test_presets_contain_the_default_widths():
    assert PRESETS["default"] == [512, 128, 64, 32, 16, 16, 3]
    assert PRESETS["tiny"] == [512, 64, 3]
    assert all(isinstance(w, int) and w > 0 for widths in PRESETS.values() for w in widths)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_cpu_and_cuda_agree():
    spec = NetworkSpec(**SMALL)
    assert (_run(spec, "cpu") - _run(spec, "cuda").cpu()).abs().max() <= 1e-4


def test_a_network_is_trainable_whenever_it_was_built(device):
    """Networks are made on first use, which can be in the middle of a render (inference mode)."""
    reg = NetRegistry(device)
    layer = CPPNLayer(id=new_id(), name="a", net=NetworkSpec(**SMALL, seed=3), z=seeded_z(3, 4))
    with torch.inference_mode():
        built = reg.get(layer)
        state = {k: v.clone() for k, v in built.state_dict().items()}
        other = CPPNLayer(id=new_id(), name="b", net=NetworkSpec(**SMALL, seed=5), z=seeded_z(5, 4))
        reg.load_state(other, state)
        reg.set_anchor(layer)
    for net in (built, reg.get(other)):
        for p in net.parameters():
            p.requires_grad_(True)  # raises on an inference tensor
    assert not any(v.is_inference() for v in reg.anchor(layer).values())


def test_a_multiplicative_filter_network_multiplies_sine_filters_of_the_inputs():
    """MFN (Fathony et al. 2021): z1 = g1(x); z(i+1) = (W_i z_i + b_i) * g(i+1)(x); out = W z + b."""
    spec = NetworkSpec(widths=[16, 16, 8], z_dim=4, activation="mfn", first_omega0=12.0)
    net = build_network(spec, "cpu")
    assert len(net.filters) == 3 and len(net.hidden) == 2 and net.readout.bias is not None
    x = torch.randn(10, 3, generator=torch.Generator().manual_seed(1))
    z = torch.tensor([0.1, -0.2, 0.3, 0.4])
    v = torch.cat([x, z.expand(10, 4)], dim=1)
    g = [torch.sin(f.weight.new_tensor(1.0) * (v @ f.weight.T + f.bias)) for f in net.filters]
    h = g[0]
    for lin, gi in zip(net.hidden, g[1:]):
        h = (h @ lin.weight.T + lin.bias) * gi
    expected = torch.sigmoid(h @ net.readout.weight.T + net.readout.bias)
    with torch.no_grad():
        assert torch.allclose(net(x, z), expected, atol=1e-5)


def test_a_multiplicative_filter_networks_frequencies_follow_first_omega0():
    low = build_network(NetworkSpec(widths=[16, 16], activation="mfn", first_omega0=5.0), "cpu")
    high = build_network(NetworkSpec(widths=[16, 16], activation="mfn", first_omega0=50.0), "cpu")
    ratio = (high.filters[0].weight.abs().max() / low.filters[0].weight.abs().max()).item()
    assert ratio == pytest.approx(10.0, rel=1e-4)
    # the phases are spread round the circle whatever the frequency
    assert high.filters[0].bias.abs().max() <= torch.pi


def test_a_multiplicative_filter_network_is_seeded_and_trains(device):
    spec = NetworkSpec(widths=[16, 16], z_dim=2, activation="mfn")
    assert torch.equal(_run(spec, device), _run(spec, device))
    net = build_network(spec, device)
    x = torch.randn(64, n_inputs(spec), device=device)
    net(x, torch.zeros(2, device=device)).mean().backward()
    assert all(p.grad is not None for p in net.parameters())


def test_a_new_sine_network_starts_at_first_omega0_15():
    # coordinates span -2..2, twice SIREN's -1..1, so 15 here waves like SIREN's 30
    assert NetworkSpec().first_omega0 == 15.0


@pytest.mark.parametrize("widths", [[32, 32], [64, 64, 64, 64, 64]])
def test_a_new_multiplicative_filter_network_has_contrast_at_any_depth(widths):
    spec = NetworkSpec(widths=widths, activation="mfn")
    net = build_network(spec, "cpu")
    x = torch.rand(4096, n_inputs(spec), generator=torch.Generator().manual_seed(0)) * 4 - 2
    with torch.no_grad():
        assert net(x, torch.tensor(seeded_z(spec.seed, spec.z_dim))).std() > 0.15
