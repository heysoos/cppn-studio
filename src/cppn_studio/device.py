import torch

DTYPE = torch.float32


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def memory_fraction(total: int) -> float:
    """How much of a card of `total` bytes the engine may take: all but about a gigabyte (a
    quarter of a small card), which the screen and other programs need."""
    keep = min(1 << 30, total // 4)
    return (total - keep) / total


def limit_memory(device) -> None:
    """Keep the engine within the card's own memory. On Windows the graphics driver does not
    report a full card: it lends the computer's own memory instead, which is many times slower,
    and a step that needs more than there is crawls rather than fails. With a limit PyTorch
    reports it, and training stops and says so."""
    device = _indexed(device)
    if device.type == "cuda":
        _, total = torch.cuda.mem_get_info(device)
        torch.cuda.set_per_process_memory_fraction(memory_fraction(total), device)
        _LIMITS[str(device)] = int(memory_fraction(total) * total)


_LIMITS: dict[str, int] = {}  # device -> the most the engine may hold there, once limited


def _indexed(device) -> torch.device:
    """`device` with its card number: a bare "cuda" means the current card."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def memory_limit(device) -> int | None:
    """The most the engine may hold on `device`, or None when it was not limited."""
    device = torch.device(device)
    return _LIMITS.get(str(_indexed(device))) if device.type == "cuda" else None


def release(device) -> None:
    """Hand back the video memory PyTorch is holding on to for reuse.

    PyTorch keeps every block it has ever used, so that the next render or training step need not
    ask the card again. Left alone, the program's share of the card only ever grows to the largest
    thing it has done, and other programs cannot have it. Nothing in use is touched.
    """
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
