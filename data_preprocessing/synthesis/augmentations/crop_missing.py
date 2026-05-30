from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image, ImageDraw


class CropMissingAugmentation:
    name = "Crop missing"
    display_name = "截取缺失"
    description = "随机挖掉一块区域，模拟拍摄时的遮挡或破损。"
    param_schema = OrderedDict(
        {
            "missing_ratio_min": {
                "type": float,
                "default": 0.1,
                "min": 0.05,
                "max": 0.5,
                "label": "缺失占比下限",
                "help": "缺失块宽高占整图的下限比例。",
            },
            "missing_ratio_max": {
                "type": float,
                "default": 0.25,
                "min": 0.05,
                "max": 0.5,
                "label": "缺失占比上限",
                "help": "缺失块宽高占整图的上限比例。",
            },
            "fill_color": {
                "type": str,
                "default": "rgba(0, 0, 0, 0)",
                "label": "填充颜色",
                "help": "用于遮挡区域的颜色，默认透明。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        ratio = self._resolve_ratio(params)
        if ratio <= 0:
            return image.convert("RGBA")
        missing_w = int(image.width * ratio)
        missing_h = int(image.height * ratio)
        x = random.randint(0, max(0, image.width - missing_w))
        y = random.randint(0, max(0, image.height - missing_h))
        result = image.convert("RGBA")
        draw = ImageDraw.Draw(result)
        fill_color = params.get("fill_color") or (0, 0, 0, 0)
        draw.rectangle([x, y, x + missing_w, y + missing_h], fill=fill_color)
        return result

    def _resolve_ratio(self, params: Dict[str, Any]) -> float:
        if "missing_ratio" in params:
            legacy_ratio = float(params.get("missing_ratio", 0.15))
            return max(0.05, min(0.9, legacy_ratio))

        min_ratio = float(params.get("missing_ratio_min", 0.1))
        max_ratio = float(params.get("missing_ratio_max", 0.25))
        lower = max(0.05, min(min_ratio, max_ratio))
        upper = min(0.9, max(min_ratio, max_ratio))
        return random.uniform(lower, upper)


def build() -> CropMissingAugmentation:
    return CropMissingAugmentation()
