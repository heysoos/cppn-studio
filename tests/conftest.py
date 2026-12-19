import pytest

from cppn_studio.device import get_device


@pytest.fixture(autouse=True)
def _own_home(tmp_path_factory, monkeypatch):
    """Tests never read or write the real ~/.cppn-studio (settings, recent files, calibration)."""
    monkeypatch.setenv("CPPN_STUDIO_HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(scope="session")
def device():
    return get_device()


@pytest.fixture
def ctx(device, tmp_path_factory):
    """A fresh render context. Its asset folder is separate so each test's tmp_path stays empty."""
    from cppn_studio.assets.store import AssetStore
    from cppn_studio.net.cppn import NetRegistry
    from cppn_studio.render.layer import RenderContext

    return RenderContext(device, AssetStore(tmp_path_factory.mktemp("assets")), NetRegistry(device))
