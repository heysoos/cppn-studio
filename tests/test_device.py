import torch

from cppn_studio.device import DTYPE, get_device


def test_device_and_dtype():
    dev = get_device()
    assert dev.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert DTYPE == torch.float32
