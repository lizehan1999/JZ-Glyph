from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image


class StretchAugmentation:
    name = "Stretch"
    display_name = "拉伸/压缩"
    description = "随机缩放文字宽高，模拟非等比缩放导致的形变。"
    param_schema = OrderedDict(
        {
            "x_scale_min": {
                "type": float,
                "default": 0.8,
                "min": 0.3,
                "max": 2.0,
                "label": "横向缩放最小值",
                "help": "相对于原图宽度的最小缩放比例。",
            },
            "x_scale_max": {
                "type": float,
                "default": 1.4,
                "min": 0.3,
                "max": 2.5,
                "label": "横向缩放最大值",
                "help": "相对于原图宽度的最大缩放比例。",
            },
            "y_scale_min": {
                "type": float,
                "default": 0.8,
                "min": 0.3,
                "max": 2.0,
                "label": "纵向缩放最小值",
                "help": "相对于原图高度的最小缩放比例。",
            },
            "y_scale_max": {
                "type": float,
                "default": 1.4,
                "min": 0.3,
                "max": 2.5,
                "label": "纵向缩放最大值",
                "help": "相对于原图高度的最大缩放比例。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        x_scale = random.uniform(params["x_scale_min"], params["x_scale_max"])
        y_scale = random.uniform(params["y_scale_min"], params["y_scale_max"])
        new_width = max(1, int(image.width * x_scale))
        new_height = max(1, int(image.height * y_scale))
        return image.resize((new_width, new_height), Image.BICUBIC)


def build() -> StretchAugmentation:
    return StretchAugmentation()
