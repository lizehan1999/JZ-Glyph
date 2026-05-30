from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image, ImageChops


class CropRedundantAugmentation:
    name = "Crop redundant"
    display_name = "截取冗余"
    description = "随机裁掉四周的空白区域，模拟切边。"
    param_schema = OrderedDict(
        {
            "max_crop_ratio": {
                "type": float,
                "default": 0.2,
                "min": 0.0,
                "max": 0.5,
                "label": "最大裁剪比例",
                "help": "每个方向最多裁掉原尺寸的该比例。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        ratio = max(0.0, min(0.5, params.get("max_crop_ratio", 0.2)))

        bbox = self._content_bbox(image)
        if bbox is None:
            return image

        left_margin, top_margin, right_edge, bottom_edge = bbox
        right_margin = image.width - right_edge
        bottom_margin = image.height - bottom_edge

        max_crop_left = min(int(image.width * ratio), max(0, left_margin))
        max_crop_right = min(int(image.width * ratio), max(0, right_margin))
        max_crop_top = min(int(image.height * ratio), max(0, top_margin))
        max_crop_bottom = min(int(image.height * ratio), max(0, bottom_margin))

        crop_left = random.randint(0, max_crop_left) if max_crop_left > 0 else 0
        crop_right = random.randint(0, max_crop_right) if max_crop_right > 0 else 0
        crop_top = random.randint(0, max_crop_top) if max_crop_top > 0 else 0
        crop_bottom = random.randint(0, max_crop_bottom) if max_crop_bottom > 0 else 0

        box = (
            crop_left,
            crop_top,
            max(crop_left + 1, image.width - crop_right),
            max(crop_top + 1, image.height - crop_bottom),
        )
        return image.crop(box)

    @staticmethod
    def _content_bbox(image: Image.Image):
        rgba = image.convert("RGBA")
        alpha = rgba.split()[-1]
        bbox = alpha.getbbox()
        if bbox:
            return bbox

        rgb = image.convert("RGB")
        background = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
        diff = ImageChops.difference(rgb, background)
        return diff.getbbox()


def build() -> CropRedundantAugmentation:
    return CropRedundantAugmentation()
