from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

from PIL import Image


class LightShadowAugmentation:
    name = "LightShadow"
    display_name = "光影模拟"
    description = "模拟光线不足或偏移导致的整幅暗角，接近手机拍摄纸张的质感。"
    param_schema = OrderedDict(
        {
            "strength_min": {
                "type": float,
                "default": 0.2,
                "min": 0.0,
                "max": 1.0,
                "label": "强度下限",
                "help": "随机采样的暗角强度下限，推荐 0.2~0.4。",
            },
            "strength_max": {
                "type": float,
                "default": 0.8,
                "min": 0.0,
                "max": 1.0,
                "label": "强度上限",
                "help": "随机采样的暗角强度上限，推荐 0.4~0.8。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        strength = self._resolve_strength(params)
        if strength <= 0:
            return image

        original_mode = image.mode
        working = image.convert("RGBA")

        shadow_layer = self._build_shadow_layer(working.size, strength)
        shaded = Image.alpha_composite(working, shadow_layer)

        if original_mode != "RGBA":
            return shaded.convert(original_mode)
        return shaded

    def _resolve_strength(self, params: Dict[str, Any]) -> float:
        if "strength" in params:
            legacy_strength = max(0.0, min(1.0, float(params.get("strength", 0.25))))
            return legacy_strength

        min_strength = float(params.get("strength_min", 0.2))
        max_strength = float(params.get("strength_max", 0.8))
        lower = max(0.0, min(min_strength, max_strength))
        upper = max(0.0, min(1.0, max(min_strength, max_strength)))
        return random.uniform(lower, upper)

    def _build_shadow_layer(self, size: tuple[int, int], strength: float) -> Image.Image:
        width, height = size
        base = int(max(width, height) * 1.6)

        # 使用径向渐变避免随机旋转导致的块状纹理，再通过裁剪偏移模拟光源偏移。
        gradient = Image.radial_gradient("L").resize((base, base), resample=Image.BICUBIC)

        offset_x = int(random.triangular(0, base - width, (base - width) / 2))
        offset_y = int(random.triangular(0, base - height, (base - height) / 2))
        mask = gradient.crop((offset_x, offset_y, offset_x + width, offset_y + height))
        mask = mask.point(lambda v: int(((v / 255) ** 1.3) * 255 * strength))

        layer = Image.new("RGBA", size, (0, 0, 0, 0))
        layer.putalpha(mask)
        return layer


def build() -> LightShadowAugmentation:
    return LightShadowAugmentation()
