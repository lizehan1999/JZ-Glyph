from __future__ import annotations

from importlib import import_module

MODULES = [
    "stretch",
    "rotate",
    "margin",
    "background",
    "light_shadow",
    "distortion",
    "reduce_resolution",
    "resize",
    "crop_redundant",
    "crop_overtrim",
    "crop_missing",
    "gaussian_noise",
    "salt_pepper_noise",
    "speckle_noise",
]


def load_augmentations():
    augmentations = []
    for module_name in MODULES:
        module = import_module(f"{__name__}.{module_name}")
        augmentations.append(module.build())
    return augmentations


AVAILABLE_AUGMENTATIONS = load_augmentations()
