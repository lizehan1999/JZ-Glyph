from __future__ import annotations

import random
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageOps


class BackgroundAugmentation:
    name = "Background"
    display_name = "添加背景"
    description = "放置到更大的画布上，可选择随机背景图或纯色，模拟复杂底纹。"
    param_schema = OrderedDict(
        {
            "canvas_scale": {
                "type": float,
                "default": 1.0,
                "min": 1.0,
                "max": 3.0,
                "label": "画布放大倍数",
                "help": "放大画布尺寸的倍数，最终背景仍会裁剪到原图大小。",
            },
            "random_offset": {
                "type": float,
                "default": 0.15,
                "min": 0.0,
                "max": 0.6,
                "label": "随机偏移幅度",
                "help": "决定贴图时中心点的随机偏移范围。",
            },
            "background_dir": {
                "type": str,
                "default": "background",
                "label": "背景素材目录",
                "help": "从该目录随机挑选背景图；若为空或没有图片，则退回纯色背景。",
            },
            "background_color": {
                "type": str,
                "default": "#f0f0f0",
                "label": "纯色背景",
                "help": "当目录里找不到素材时使用的纯色。",
            },
        }
    )

    _background_cache: Dict[Path, List[Path]] = {}

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        target_size = image.size
        scale = max(1.0, params.get("canvas_scale", 1.0))
        canvas_size = (int(target_size[0] * scale), int(target_size[1] * scale))
        background = self._build_background(canvas_size, image.mode, params)

        offset_ratio = params.get("random_offset", 0.0)
        max_x = int((background.width - target_size[0]) * offset_ratio)
        max_y = int((background.height - target_size[1]) * offset_ratio)
        rand_x = random.randint(-max_x, max_x) if max_x > 0 else 0
        rand_y = random.randint(-max_y, max_y) if max_y > 0 else 0
        x = max(0, (background.width - target_size[0]) // 2 + rand_x)
        y = max(0, (background.height - target_size[1]) // 2 + rand_y)
        cropped = background.crop((x, y, x + target_size[0], y + target_size[1]))

        cropped.paste(image, (0, 0), image if image.mode == "RGBA" else None)
        return cropped

    def _build_background(self, size: tuple[int, int], mode: str, params: Dict[str, Any]) -> Image.Image:
        directory = Path(params.get("background_dir", "background")).expanduser()
        candidates = self._list_backgrounds(directory)
        if candidates:
            chosen = random.choice(candidates)
            with Image.open(chosen) as bg_img:
                converted = bg_img.convert("RGBA" if mode == "RGBA" else "RGB")
                centering = (random.uniform(0.25, 0.75), random.uniform(0.25, 0.75))
                fitted = ImageOps.fit(converted, size, method=Image.BICUBIC, centering=centering)
                return fitted.convert(mode)
        color = params.get("background_color", "#f0f0f0")
        return Image.new(mode, size, color)

    def _list_backgrounds(self, directory: Path) -> List[Path]:
        if not directory.exists() or not directory.is_dir():
            return []
        cached = self._background_cache.get(directory)
        if cached is not None:
            return cached
        image_paths = [
            path
            for path in directory.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        self._background_cache[directory] = image_paths
        return image_paths


def build() -> BackgroundAugmentation:
    return BackgroundAugmentation()
