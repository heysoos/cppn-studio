"""Hidden-width presets, taken from the configurations marked as pretty in the Dissertation sandbox notebook."""

PRESETS: dict[str, list[int]] = {
    "default": [512, 128, 64, 32, 16, 16, 3],
    "wide-narrow": [512, 32, 32, 16],
    "bottleneck": [512, 16, 512, 32, 16, 3],
    "soft": [512, 64, 64, 3],
    "deep": [128, 64, 32, 16, 16, 5],
    "zigzag": [256, 128, 64, 16, 64, 16, 3],
    "tiny": [512, 64, 3],
    "fourier": [256, 128, 64, 3, 64],
}
