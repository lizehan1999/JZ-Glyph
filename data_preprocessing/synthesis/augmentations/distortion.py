from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image


class DistortionAugmentation:
    name = "Distortion"
    display_name = "透视扭曲"
    description = "对图像做轻微透视变换，模拟纸张被拉扯或拍摄角度变化。"
    param_schema = OrderedDict(
        {
            "strength_min": {
                "type": float,
                "default": 0.05,
                "min": 0.0,
                "max": 0.5,
                "label": "强度下限",
                "help": "随机采样的扭曲强度下限。",
            },
            "strength_max": {
                "type": float,
                "default": 0.2,
                "min": 0.0,
                "max": 0.5,
                "label": "强度上限",
                "help": "随机采样的扭曲强度上限。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        width, height = image.size
        strength = self._resolve_strength(params)
        if strength <= 0:
            return image
        coeffs = self._random_perspective(strength)
        original_mode = image.mode
        working = image.convert("RGBA")
        transformed = working.transform(
            (width, height), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(0, 0, 0, 0)
        )
        if original_mode != "RGBA":
            return transformed.convert(original_mode)
        return transformed

    def _resolve_strength(self, params: Dict[str, Any]) -> float:
        if "strength" in params:
            legacy_strength = float(params.get("strength", 0.15))
            return max(0.0, min(0.5, legacy_strength))

        min_strength = float(params.get("strength_min", 0.05))
        max_strength = float(params.get("strength_max", 0.2))
        lower = max(0.0, min(min_strength, max_strength))
        upper = max(0.0, min(0.5, max(min_strength, max_strength)))
        return random.uniform(lower, upper)

    def _random_perspective(self, strength: float):
        def rand():
            return random.uniform(-strength, strength)

        return (
            1 + rand(),
            rand(),
            rand() * 0.3,
            rand(),
            1 + rand(),
            rand() * 0.3,
            rand() * 0.002,
            rand() * 0.002,
        )


def build() -> DistortionAugmentation:
    return DistortionAugmentation()
