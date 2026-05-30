from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image, ImageOps


class MarginAugmentation:
    name = "Margin"
    display_name = "加白边"
    description = "为图像四周添加随机宽度的边距，模拟拍摄时的留白。"
    param_schema = OrderedDict(
        {
            "margin_ratio_min": {
                "type": float,
                "default": 0.1,
                "min": 0.0,
                "max": 0.5,
                "label": "最小边距占比",
                "help": "边距宽度占最长边长度的最小比例。",
            },
            "margin_ratio_max": {
                "type": float,
                "default": 0.25,
                "min": 0.0,
                "max": 0.8,
                "label": "最大边距占比",
                "help": "边距宽度占最长边长度的最大比例。",
            },
            "margin_color": {
                "type": str,
                "default": "rgba(0, 0, 0, 0)",
                "label": "边距颜色",
                "help": "用于填充外边框的颜色，默认透明。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        image_rgba = image.convert("RGBA")

        min_ratio = min(params.get("margin_ratio_min", 0.0), params.get("margin_ratio_max", 0.0))
        max_ratio = max(params.get("margin_ratio_min", 0.0), params.get("margin_ratio_max", 0.0))
        margin_ratio = random.uniform(min_ratio, max_ratio)
        margin = int(max(image_rgba.size) * margin_ratio)
        if margin <= 0:
            return image_rgba
        fill_color = params.get("margin_color") or (0, 0, 0, 0)
        return ImageOps.expand(image_rgba, border=margin, fill=fill_color)


def build() -> MarginAugmentation:
    return MarginAugmentation()
