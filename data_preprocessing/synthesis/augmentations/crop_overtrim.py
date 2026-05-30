from __future__ import annotations

import random
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageChops

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class CropOvertrimAugmentation:
    name = "Crop overtrim"
    display_name = "截取过度"
    description = "随机截掉真实内容后，用其它图片的边缘补齐，模拟截多了的情况。"

    _source_cache: Dict[str, List[Path]] = {}

    param_schema = OrderedDict(
        {
            "max_trim_ratio": {
                "type": float,
                "default": 0.15,
                "min": 0.05,
                "max": 0.4,
                "label": "最大截取比例",
                "help": "单侧最多截掉原图的该比例，实际取值会在 0~此比例间随机。",
            },
            "edge_source_dir": {
                "type": str,
                "default": "data/GuangLing",
                "label": "边缘素材目录",
                "help": "用于补齐边缘的图片目录，会随机挑选其边缘内容拼接。",
            },
            "max_other_edges": {
                "type": int,
                "default": 2,
                "min": 0,
                "max": 4,
                "label": "最多使用其他边缘数量",
                "help": "最多使用多少个边（0~4）来自其他图片，其余边缘由原图补齐。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        ratio = max(0.01, min(0.4, params.get("max_trim_ratio", 0.15)))
        edge_dir = params.get("edge_source_dir") or "data/GuangLing"

        bbox = self._content_bbox(image)
        if bbox is None:
            return image

        left_margin, top_margin, right_edge, bottom_edge = bbox
        right_margin = image.width - right_edge
        bottom_margin = image.height - bottom_edge

        left = self._random_trim(image.width, ratio, left_margin)
        right = self._random_trim(image.width, ratio, right_margin)
        top = self._random_trim(image.height, ratio, top_margin)
        bottom = self._random_trim(image.height, ratio, bottom_margin)

        inner_width = image.width - left - right
        inner_height = image.height - top - bottom
        if inner_width < 1:
            right = max(0, image.width - left - 1)
            inner_width = image.width - left - right
        if inner_height < 1:
            bottom = max(0, image.height - top - 1)
            inner_height = image.height - top - bottom

        if inner_width < 2 or inner_height < 2:
            return image

        base = image.convert("RGBA")
        cropped = base.crop((left, top, image.width - right, image.height - bottom))
        canvas = Image.new("RGBA", image.size)
        canvas.paste(cropped, (left, top))

        sources = self._load_source_images(edge_dir)
        edges = {
            "left": {
                "size": left,
                "orientation": "vertical",
                "paste_pos": (0, top),
                "width": left,
                "height": inner_height,
                "source_edge": "right",
                "fallback_edge": "left",
            },
            "right": {
                "size": right,
                "orientation": "vertical",
                "paste_pos": (image.width - right, top),
                "width": right,
                "height": inner_height,
                "source_edge": "left",
                "fallback_edge": "right",
            },
            "top": {
                "size": top,
                "orientation": "horizontal",
                "paste_pos": (0, 0),
                "width": image.width,
                "height": top,
                "source_edge": "bottom",
                "fallback_edge": "top",
            },
            "bottom": {
                "size": bottom,
                "orientation": "horizontal",
                "paste_pos": (0, image.height - bottom),
                "width": image.width,
                "height": bottom,
                "source_edge": "top",
                "fallback_edge": "bottom",
            },
        }

        available_edges = [name for name, info in edges.items() if info["size"] > 0]
        max_other_edges = int(params.get("max_other_edges", 2) or 0)
        max_other_edges = max(0, min(4, max_other_edges))
        max_other_edges = min(max_other_edges, len(available_edges))
        use_other_count = 0
        if available_edges and max_other_edges > 0:
            use_other_count = random.randint(1, max_other_edges)
        use_other_set = set(random.sample(available_edges, use_other_count)) if use_other_count else set()

        for name, info in edges.items():
            size = info["size"]
            if size <= 0:
                continue
            width = info.get("width", 0)
            height = info.get("height", 0)
            if width <= 0 or height <= 0:
                continue
            if name in use_other_set:
                strip = self._sample_strip(
                    base,
                    sources,
                    width,
                    height,
                    orientation=info["orientation"],
                    edge_position=info["source_edge"],
                )
            else:
                strip = self._fallback_strip(
                    base,
                    width,
                    height,
                    orientation=info["orientation"],
                    edge_position=info["fallback_edge"],
                )
            canvas.paste(strip, info["paste_pos"])
        return canvas

    @staticmethod
    def _random_trim(size: int, ratio: float, margin: int) -> int:
        max_trim = min(size - 1, int(size * random.uniform(0, ratio)))
        if max_trim <= 0:
            return 0
        desired_min = min(max_trim, max(0, margin) + 1)
        return random.randint(desired_min, max_trim)

    @staticmethod
    def _content_bbox(image: Image.Image) -> Tuple[int, int, int, int] | None:
        rgba = image.convert("RGBA")
        alpha = rgba.split()[-1]
        bbox = alpha.getbbox()
        if bbox:
            return bbox

        rgb = image.convert("RGB")
        background = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
        diff = ImageChops.difference(rgb, background)
        return diff.getbbox()

    @classmethod
    def _load_source_images(cls, directory: str) -> List[Path]:
        path = Path(directory).expanduser()
        try:
            cache_key = str(path.resolve())
        except FileNotFoundError:
            cache_key = str(path)
        if cache_key not in cls._source_cache:
            if path.is_dir():
                cls._source_cache[cache_key] = [
                    p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
                ]
            else:
                cls._source_cache[cache_key] = []
        return cls._source_cache[cache_key]

    def _sample_strip(
        self,
        original: Image.Image,
        sources: List[Path],
        width: int,
        height: int,
        orientation: str,
        edge_position: str,
    ) -> Image.Image:
        sampled = self._sample_from_sources(sources)
        if sampled is None:
            return self._fallback_strip(original, width, height, orientation, edge_position)
        if orientation == "vertical":
            return self._extract_vertical(sampled, width, height, edge_position)
        return self._extract_horizontal(sampled, width, height, edge_position)

    @staticmethod
    def _sample_from_sources(sources: List[Path]) -> Image.Image | None:
        if not sources:
            return None
        for _ in range(3):
            candidate = random.choice(sources)
            try:
                with Image.open(candidate) as img:
                    return img.convert("RGBA")
            except Exception:  # pragma: no cover - 读图失败时重试
                continue
        return None

    @staticmethod
    def _extract_vertical(
        image: Image.Image, width: int, height: int, edge_position: str
    ) -> Image.Image:
        resized = image
        if image.width < width:
            new_height = max(image.height, height)
            resized = image.resize((width, new_height))
        x = 0 if edge_position == "left" else max(0, resized.width - width)
        if resized.height < height:
            resized = resized.resize((resized.width, height))
        y = 0 if resized.height == height else random.randint(0, resized.height - height)
        strip = resized.crop((x, y, x + width, y + height))
        if strip.height != height:
            strip = strip.resize((width, height))
        return strip

    @staticmethod
    def _extract_horizontal(
        image: Image.Image, width: int, height: int, edge_position: str
    ) -> Image.Image:
        resized = image
        if image.height < height:
            new_width = max(image.width, width)
            resized = image.resize((new_width, height))
        y = 0 if edge_position == "top" else max(0, resized.height - height)
        if resized.width < width:
            resized = resized.resize((width, resized.height))
        x = 0 if resized.width == width else random.randint(0, resized.width - width)
        strip = resized.crop((x, y, x + width, y + height))
        if strip.width != width:
            strip = strip.resize((width, height))
        return strip

    @staticmethod
    def _fallback_strip(
        image: Image.Image, width: int, height: int, orientation: str, edge_position: str
    ) -> Image.Image:
        if orientation == "vertical":
            if edge_position == "right":
                edge = image.crop((max(0, image.width - 1), 0, image.width, image.height))
            else:
                edge = image.crop((0, 0, 1, image.height))
            return edge.resize((width, height))
        if edge_position == "bottom":
            edge = image.crop((0, max(0, image.height - 1), image.width, image.height))
        else:
            edge = image.crop((0, 0, image.width, 1))
        return edge.resize((width, height))


def build() -> CropOvertrimAugmentation:
    return CropOvertrimAugmentation()
