"""The shortcuts that make the engine fast must not change what it draws or learns."""

import json

import pytest
import torch
import torch.nn.functional as F

from cppn_studio.document.model import CPPNLayer, Document, Canvas, NetworkSpec
from cppn_studio.document.serialize import doc_from_json, doc_to_json
from cppn_studio.net import expr
from cppn_studio.net.coords import Region, canvas_region, region_grid
from cppn_studio.net.cppn import _ACTS, build_network, layer_activation

SPECS = {
    "default": NetworkSpec(seed=3),
    "wide": NetworkSpec(widths=[64, 64, 64], seed=1),
    "one layer": NetworkSpec(widths=[32], seed=1),
    "bottleneck": NetworkSpec(widths=[2, 64, 16], seed=1),
    "linear in the middle": NetworkSpec(widths=[64, 32, 32, 8], activations=["tanh", "none", "sin"], seed=2),
    "linear throughout": NetworkSpec(widths=[64, 32, 16], activations=["none", "none", "none"], seed=2),
    "no linear layer": NetworkSpec(widths=[64, 32], activations=["sin", "tanh"], seed=2),
    "fourier": NetworkSpec(widths=[128, 32, 16], fourier=True, seed=5),
    "octaves": NetworkSpec(widths=[128, 32, 16], fourier=True, fourier_mode="octaves", seed=5),
}


def _layer_by_layer(net, inputs, z):
    """The definition in net/cppn.py's docstring, one layer at a time."""
    spec = net.spec
    u = (net.features(inputs) if net.fourier else inputs) @ net.inp.weight.T + net.zin.weight @ (spec.z_scale * z)
    u = _ACTS[layer_activation(spec, 0)](u)
    for i, lin in enumerate(net.hidden):
        u = _ACTS[layer_activation(spec, i + 1)](u @ lin.weight.T + lin.bias)
    return torch.sigmoid(u @ net.readout.weight.T)


@pytest.mark.parametrize("name", SPECS)
def test_a_network_is_the_same_function_and_learns_the_same_with_its_linear_layers_folded(name):
    spec = SPECS[name]
    net = build_network(spec, "cpu").double()  # in double, so only a real difference shows
    g = torch.Generator().manual_seed(0)
    x, z = torch.rand(200, 3, generator=g).double() * 4 - 2, torch.randn(spec.z_dim, generator=g).double()
    want = _layer_by_layer(net, x, z)
    got = net(x, z)
    assert torch.allclose(got, want, atol=1e-11)
    aim = torch.rand(200, 3, generator=g).double()
    params = list(net.parameters())
    a = torch.autograd.grad(((want - aim) ** 2).mean(), params)
    b = torch.autograd.grad(((got - aim) ** 2).mean(), params)
    assert all(torch.allclose(p, q, atol=1e-11) for p, q in zip(a, b))


def test_the_default_network_never_works_out_its_wide_linear_layer_per_pixel(monkeypatch):
    widest = []
    real = F.linear
    monkeypatch.setattr(F, "linear", lambda x, *a, **k: (lambda out: (widest.append(out.shape[-1] if out.dim() == 2 else 0), out)[1])(real(x, *a, **k)))
    net = build_network(NetworkSpec(), "cpu")
    net(torch.rand(50, 3), torch.zeros(16))
    assert widest and max(widest) == 128  # not 512


def test_the_pixel_grid_is_exactly_the_pixel_centres_worked_out_in_double(device):
    for region in (canvas_region(Canvas(300, 200)), Region(-0.123456789, 0.2, 0.0371, 0.31, 97, 41)):
        dx, dy = (region.x1 - region.x0) / region.width, (region.y1 - region.y0) / region.height
        xs = region.x0 + (torch.arange(region.width, dtype=torch.float64) + 0.5) * dx
        ys = region.y0 + (torch.arange(region.height, dtype=torch.float64) + 0.5) * dy
        grid = region_grid(region, device).cpu()
        assert grid.shape == (region.height, region.width, 2) and grid.dtype == torch.float32
        assert torch.equal(grid[..., 0], xs.float().expand(region.height, -1)) and torch.equal(grid[..., 1], ys.float()[:, None].expand(-1, region.width))
        grid[0, 0] = 5.0  # a grid of its own, not a view of one row


def test_an_expression_works_out_only_the_variables_it_names(monkeypatch):
    asked = []
    monkeypatch.setattr(torch, "atan2", lambda *a, _f=torch.atan2: (asked.append("a"), _f(*a))[1])
    x, y = torch.rand(9), torch.rand(9)
    expr.evaluate("sin(x) + y * r", x, y)
    assert not asked
    expr.evaluate("a", x, y)
    assert asked


def test_the_socket_does_not_compress_what_never_leaves_the_computer():
    from fastapi import FastAPI

    from cppn_studio.app.main import free_port, start_server

    server, thread = start_server(FastAPI(), free_port())
    try:
        assert server.config.ws_per_message_deflate is False
    finally:
        server.should_exit = True
        thread.join(10)


def test_a_document_reads_the_same_whether_written_for_people_or_for_speed():
    doc = Document(Canvas(300, 200), [CPPNLayer(id="a", name="ä", net=NetworkSpec(), z=[0.1] * 16)])
    assert json.loads(doc_to_json(doc)) == json.loads(doc_to_json(doc, indent=2))
    assert "\n" not in doc_to_json(doc) and doc_from_json(doc_to_json(doc)) == doc


def test_gamut_clip_treats_each_colour_as_it_would_alone(device):
    from cppn_studio.render import colour_space as cs

    g = torch.Generator().manual_seed(0)
    lab = torch.rand(6, 50, 3, generator=g) * torch.tensor([1.2, 0.8, 0.8]) - torch.tensor([0.1, 0.4, 0.4])  # in and out of gamut
    lab = lab.to(device).requires_grad_(True)
    together = cs.gamut_clip(lab)
    alone = torch.stack([cs.gamut_clip(c[None])[0] for c in lab.reshape(-1, 3)]).reshape(together.shape)
    assert together.shape == lab.shape and torch.allclose(together, alone, atol=1e-6)
    assert ((together >= 0) & (together <= 1)).all()
    together.sum().backward()
    assert torch.isfinite(lab.grad).all() and (lab.grad != 0).any()
    grey = torch.tensor([[0.5, 0.0, 0.0]], device=device)
    assert torch.allclose(cs.gamut_clip(grey), cs.oklab_to_linear(grey), atol=1e-6)


def test_matrices_kept_from_a_render_still_train(device):
    from cppn_studio.render import colour_space as cs

    cs._matrix.cache_clear()
    with torch.inference_mode():
        cs.oklab_to_srgb(torch.rand(4, 3, device=device))
    lab = torch.full((4, 3), 0.3, device=device, requires_grad=True)
    cs.oklab_to_srgb(lab).sum().backward()
    assert lab.grad is not None


def test_a_run_saved_on_one_device_is_carried_on_the_way_this_one_runs():
    from cppn_studio.train.trainer import _as_run_here

    p = torch.nn.Parameter(torch.ones(3))
    p.grad = torch.ones(3)
    old = torch.optim.Adam([p], lr=1e-3)
    old.step()
    saved = old.state_dict()
    saved["param_groups"][0]["fused"] = True
    fresh = torch.optim.Adam([p], lr=1e-3)
    fresh.load_state_dict(_as_run_here(saved, fresh))
    assert not fresh.param_groups[0]["fused"] and float(fresh.state[p]["step"]) == 1
    fresh.step()


def test_layers_hidden_under_an_opaque_network_are_not_drawn_and_nothing_changes(ctx, monkeypatch):
    from cppn_studio.composite import compositor as C
    from cppn_studio.document.model import FillLayer, Mask

    def network(i, **more):
        return CPPNLayer(id=i, name=i, net=NetworkSpec(widths=[16, 8], seed=ord(i), **more.pop("net", {})), z=[0.1] * 16, **more)

    drawn = []
    real = C.render_layer
    monkeypatch.setattr(C, "render_layer", lambda layer, *a, **k: (drawn.append(layer.id), real(layer, *a, **k))[1])
    region = canvas_region(Canvas(30, 20))

    def picture(*layers):
        drawn.clear()
        return C.composite_region(Document(Canvas(30, 20), list(layers)), region, ctx), list(drawn)

    fill = FillLayer(id="f", name="f", color="#ff000080")
    over = network("c", opacity=0.5, blend="multiply")
    got, ids = picture(network("a"), fill, network("b"), over)
    assert ids == ["b", "c"]
    with monkeypatch.context() as m:
        m.setattr(C, "hides_below", lambda layer: False)
        want, ids = picture(network("a"), fill, network("b"), over)
    assert ids == ["a", "f", "b", "c"] and torch.allclose(got, want, atol=1e-6)
    # anything that lets the layers below show through, and they are drawn
    for see_through in (network("b", opacity=0.9), network("b", blend="screen"), network("b", net={"alpha": True}), network("b", mask=Mask(layer="b", channel="r"))):
        assert picture(network("a"), see_through)[1][0] == "a"
    assert picture(network("a"), network("b", visible=False))[1] == ["a"]
    assert picture(network("a"), network("b", target=True))[1] == ["a"]
    assert picture(network("a"), network("b"), network("c", clip=True))[1] == ["b", "c"]


def test_the_engine_learns_how_fast_it_draws():
    from cppn_studio.render.bench import Speeds, px_per_sec

    a, b = NetworkSpec(), NetworkSpec(widths=[64, 64])
    speeds = Speeds(2e11)
    assert speeds.px_per_sec(a) == px_per_sec(a, 2e11)
    speeds.drew(a, 1_000_000, 0.02)
    assert speeds.px_per_sec(a) == pytest.approx(5e7)
    assert speeds.px_per_sec(b) == pytest.approx(px_per_sec(b, speeds.mads_per_sec)) and speeds.px_per_sec(b) > px_per_sec(b, 2e11)
    speeds.drew(a, 1_000_000, 0.04)  # the card got hot: it follows
    assert 2.5e7 < speeds.px_per_sec(a) < 5e7
    known = speeds.px_per_sec(a)
    speeds.drew(a, 5000, 0.01)  # a thumbnail says nothing about the network
    assert speeds.px_per_sec(a) == known


def test_a_slice_of_training_ends_at_the_next_step_when_something_waits(tmp_path):
    from cppn_studio.app.session import Session

    s = Session("cpu", tmp_path / "work", tmp_path / "home", seed=1)
    layer = s.doc.layers[0].id
    s.apply({"op": "set_net", "id": layer, "props": {"widths": [8, 8]}})
    s.apply({"op": "set_train", "id": layer, "props": {"resolution": 64, "objectives": [{"id": "v", "kind": "image", "source": "vignette"}]}})
    s.train_start(layer)
    assert s.train_run(30, waiting=lambda: True)["steps"] == 1
    waiting = iter([False, False, True])
    assert s.train_run(30, waiting=lambda: next(waiting))["steps"] == 3
    assert s.trainer.status == "running"
    s.train_stop()


def _unpacked(extra, data, w, h):
    """What the canvas makes of a packed picture (compositor.ts, store)."""
    import numpy as np

    if extra.get("channels") == 3:
        return np.dstack([np.frombuffer(data, np.uint8).reshape(h, w, 3), np.full((h, w), 255, np.uint8)])
    out = np.zeros((h, w, 4), np.uint8)
    x, y, bw, bh = extra.get("box", (0, 0, w, h))
    out[y : y + bh, x : x + bw] = np.frombuffer(data, np.uint8).reshape(bh, bw, 4)
    return out


def test_a_picture_is_sent_without_what_the_canvas_can_fill_in(device):
    import numpy as np

    from cppn_studio.app.server import _pack, _to_bytes

    g = torch.Generator().manual_seed(0)
    rgba = torch.rand(20, 30, 4, generator=g).to(device)

    def whole(t):
        return np.frombuffer(_to_bytes(t), np.uint8).reshape(20, 30, 4)

    assert _pack(rgba)[0] == {} and np.array_equal(_unpacked(*_pack(rgba), 30, 20), whole(rgba))
    opaque = rgba.clone()
    opaque[..., 3] = 1.0
    extra, data = _pack(opaque)
    assert extra == {"channels": 3} and len(data) == 20 * 30 * 3 and np.array_equal(_unpacked(extra, data, 30, 20), whole(opaque))
    cut = rgba.clone()
    cut[..., 3] = 0.0
    cut[5:9, 12:20, 3] = 0.5
    extra, data = _pack(cut)
    assert extra == {"box": [11, 4, 10, 6]} and len(data) == 10 * 6 * 4  # a pixel around, for smooth edges
    got = _unpacked(extra, data, 30, 20)
    assert np.array_equal(got[..., 3], whole(cut)[..., 3]) and np.array_equal(got[4:10, 11:21], whole(cut)[4:10, 11:21])
    cut[0, 0, 3] = 1.0  # up against the corner
    assert _pack(cut)[0] == {"box": [0, 0, 21, 10]}
    cut[..., 3] = 0.001  # less than one level: nothing to see
    assert _pack(cut) == ({"box": [0, 0, 0, 0]}, b"")


def test_messages_arrive_in_order_and_a_slow_window_holds_the_engine_back():
    import asyncio
    import threading

    from cppn_studio.app.server import IN_FLIGHT, Connection

    class Slow:
        def __init__(self):
            self.got = []

        async def send_text(self, text):
            await asyncio.sleep(0.02)
            self.got.append(json.loads(text))

    async def run():
        ws = Slow()
        conn = Connection(ws, asyncio.get_running_loop())
        ahead = []

        def engine():
            for i in range(12):
                conn.send(i)
                ahead.append(i + 1 - len(ws.got))

        thread = threading.Thread(target=engine)
        thread.start()
        while thread.is_alive() or len(ws.got) < 12:
            await asyncio.sleep(0.005)
        return ws.got, ahead

    got, ahead = asyncio.run(asyncio.wait_for(run(), 10))
    assert got == list(range(12)) and max(ahead) <= IN_FLIGHT + 1


class _Counted(torch.utils._python_dispatch.TorchDispatchMode):
    """Counts the operations run on tensors of at least `size` numbers (0: all of them)."""

    def __init__(self, size=0):
        super().__init__()
        self.size, self.names = size, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        views = ("view", "expand", "split", "slice", "select", "t.", "transpose", "detach", "unsqueeze", "unbind", "alias", "chunk")
        if isinstance(out, torch.Tensor) and out.numel() >= max(self.size, 1) and not any(v in str(func) for v in views):
            self.names.append(str(func))
        return out


@pytest.mark.parametrize("mode", ["classic", "gaussian", "octaves"])
def test_fourier_waves_are_folded_into_the_layers_around_them(mode):
    """Each wave's frequency, phase and size go into the matrices once, not into every pixel."""
    spec = NetworkSpec(widths=[128, 32, 16], fourier=True, fourier_mode=mode, fourier_dim=64, seed=5)
    net = build_network(spec, "cpu").double()
    if mode != "classic":
        net.band.copy_(torch.linspace(1, 0, 64))  # half open, as in a coarse-to-fine run
    g = torch.Generator().manual_seed(0)
    x, z = torch.rand(500, 3, generator=g).double() * 4 - 2, torch.randn(spec.z_dim, generator=g).double()
    want = _layer_by_layer(net, x, z)
    with torch.no_grad(), _Counted(500 * 64) as wide:
        got = net(x, z)
    assert torch.allclose(got, want, atol=1e-11)
    assert len(wide.names) <= 5, wide.names  # the angles, a cosine, a sine, both side by side
    params = list(net.parameters())
    a = torch.autograd.grad((want**2).mean(), params)
    b = torch.autograd.grad((net(x, z) ** 2).mean(), params)
    assert all(torch.allclose(p, q, atol=1e-11) for p, q in zip(a, b))


def test_structure_blurs_its_pictures_together(monkeypatch):
    from cppn_studio.train import losses as L

    g = torch.Generator().manual_seed(0)
    a, b, weight = (torch.rand(40, 60, generator=g).double() for _ in range(3))
    x = torch.arange(11).double() - 5
    k = torch.exp(-(x**2) / 4.5)
    window = (k[:, None] * k[None, :] / k.sum() ** 2)[None, None]
    blur = lambda t: F.conv2d(F.pad(t[None, None], (5, 5, 5, 5), mode="replicate"), window)[0, 0]  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, both = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    score = L.SSIM_MID / (L.SSIM_MID + (ma - mb) ** 2) * (2 * both + 0.0009) / (va + vb + 0.0009)
    calls, real = [], F.conv2d
    monkeypatch.setattr(F, "conv2d", lambda *p, **q: (calls.append(1), real(*p, **q))[1])
    with torch.inference_mode():  # a chart may be the first to ask: what it keeps must still be trainable
        L.ssim(a, b)
    calls.clear()
    a.requires_grad_(True)
    got = L.ssim(a, b, weight)
    assert torch.allclose(got, (score * weight).sum() / weight.sum(), atol=1e-9)
    assert len(calls) == 1
    got.backward()
    assert a.grad.abs().sum() > 0


def test_the_weight_anchor_costs_the_same_few_operations_for_any_depth():
    from cppn_studio.train import losses as L

    counts = []
    for widths in ([32], [32, 24, 16, 16, 8]):
        net = build_network(NetworkSpec(widths=widths, seed=1), "cpu").double()
        original = {k: v + 0.01 * torch.randn_like(v) for k, v in net.state_dict().items()}
        want = sum(((p - original[n]) ** 2).sum() for n, p in net.named_parameters()) / sum((v**2).sum() for v in original.values())
        with _Counted() as ops:
            got = L.weight_distance(net, original)
        assert torch.allclose(got, want, rtol=1e-12)
        counts.append(len(ops.names))
    assert counts[0] == counts[1] <= 9
