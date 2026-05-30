from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image


class ReduceResolutionAugmentation:
    name = "Reduce resolution"
    display_name = "降低分辨率"
    description = "先缩小再放大，模拟模糊或低清晰度拍摄。"
    param_schema = OrderedDict(
        {
            "downscale_factor_min": {
                "type": float,
                "default": 0.4,
                "min": 0.05,
                "max": 0.95,
                "label": "缩放比例下限",
                "help": "随机采样的缩放比例下限。",  # 越小越模糊
            },
            "downscale_factor_max": {
                "type": float,
                "default": 0.7,
                "min": 0.05,
                "max": 0.95,
                "label": "缩放比例上限",
                "help": "随机采样的缩放比例上限。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        factor = self._resolve_factor(params)
        if factor <= 0:
            return image
        width = max(1, int(image.width * factor))
        height = max(1, int(image.height * factor))
        low_res = image.resize((width, height), Image.BILINEAR)
        return low_res.resize(image.size, Image.NEAREST)

    def _resolve_factor(self, params: Dict[str, Any]) -> float:
        if "downscale_factor" in params:
            legacy_factor = float(params.get("downscale_factor", 0.5))
            return min(0.99, max(0.05, legacy_factor))

        min_factor = float(params.get("downscale_factor_min", 0.4))
        max_factor = float(params.get("downscale_factor_max", 0.7))
        lower = max(0.05, min(min_factor, max_factor))
        upper = min(0.99, max(min_factor, max_factor))
        return random.uniform(lower, upper)


def build() -> ReduceResolutionAugmentation:
    return ReduceResolutionAugmentation()
