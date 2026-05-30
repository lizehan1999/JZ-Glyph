from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image


class RotateAugmentation:
    name = "Rotate"
    display_name = "随机旋转"
    description = "在设定范围内随机旋转图像，模拟倾斜扫描。"
    param_schema = OrderedDict(
        {
            "max_angle": {
                "type": float,
                "default": 15.0,
                "min": 0.0,
                "max": 90.0,
                "label": "最大旋转角",
                "help": "将在 ±该角度之间随机旋转。",
            },
            "fill_color": {
                "type": str,
                "default": "rgba(0, 0, 0, 0)",
                "label": "空白填充色",
                "help": "旋转后空白区域的填充颜色，默认透明。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        angle = random.uniform(-params["max_angle"], params["max_angle"])
        fill_color = params.get("fill_color") or (0, 0, 0, 0)
        return image.convert("RGBA").rotate(angle, expand=True, fillcolor=fill_color)


def build() -> RotateAugmentation:
    return RotateAugmentation()
