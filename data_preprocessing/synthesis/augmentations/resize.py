from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict

from PIL import Image


class ResizeAugmentation:
    name = "Resize"
    display_name = "调整大小"
    description = "按指定像素宽高缩放图像，可自由设置长宽。"
    param_schema = OrderedDict(
        {
            "target_width": {
                "type": int,
                "default": 512,
                "min": 1,
                "max": 4096,
                "label": "目标宽度 (px)",
                "help": "输出图像的宽度，单位像素。",
            },
            "target_height": {
                "type": int,
                "default": 512,
                "min": 1,
                "max": 4096,
                "label": "目标高度 (px)",
                "help": "输出图像的高度，单位像素。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        width = max(1, int(params.get("target_width", image.width)))
        height = max(1, int(params.get("target_height", image.height)))
        return image.resize((width, height), Image.Resampling.LANCZOS)


def build() -> ResizeAugmentation:
    return ResizeAugmentation()
