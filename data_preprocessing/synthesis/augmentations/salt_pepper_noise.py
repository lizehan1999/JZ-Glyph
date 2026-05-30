from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

import numpy as np
from PIL import Image


class SaltPepperNoiseAugmentation:
    name = "Salt pepper noise"
    display_name = "椒盐噪声"
    description = "随机撒入黑白噪点，模拟纸面脏污或感光颗粒。"
    param_schema = OrderedDict(
        {
            "noise_mode": {
                "type": str,
                "default": "范围随机",
                "options": ["范围随机", "固定参数"],
                "label": "噪声模式",
                "help": "固定参数使用下方固定噪点比例；范围随机则在最小/最大之间采样。",
            },
            "amount_min": {
                "type": float,
                "default": 0.01,
                "min": 0.0,
                "max": 0.3,
                "label": "噪点比例下限",
                "help": "随机模式下噪点占总像素的最小比例。",
            },
            "amount_max": {
                "type": float,
                "default": 0.05,
                "min": 0.0,
                "max": 0.6,
                "label": "噪点比例上限",
                "help": "随机模式下噪点占总像素的最大比例。",
            },
            "amount_fixed": {
                "type": float,
                "default": 0.03,
                "min": 0.0,
                "max": 0.5,
                "label": "固定噪点比例",
                "help": "当模式为固定参数时使用。",
            },
            "salt_ratio": {
                "type": float,
                "default": 0.5,
                "min": 0.0,
                "max": 1.0,
                "label": "白噪点比例",
                "help": "白色噪点占比，剩余为黑色噪点。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        mode = params.get("noise_mode", "范围随机")
        amount = self._resolve_amount(mode, params)
        if amount <= 0:
            return image
        salt_ratio = float(params.get("salt_ratio", 0.5))
        array = np.array(image)
        noisy = array.copy()
        total_pixels = array.shape[0] * array.shape[1]
        num_salt = int(total_pixels * amount * salt_ratio)
        num_pepper = int(total_pixels * amount * (1 - salt_ratio))
        self._scatter(noisy, num_salt, 255)
        self._scatter(noisy, num_pepper, 0)
        return Image.fromarray(noisy, mode=image.mode)

    def _resolve_amount(self, mode: str, params: Dict[str, Any]) -> float:
        if mode == "固定参数":
            return float(params.get("amount_fixed", 0.03))
        amount_min = float(min(params.get("amount_min", 0.0), params.get("amount_max", 0.0)))
        amount_max = float(max(params.get("amount_min", 0.0), params.get("amount_max", 0.0)))
        return random.uniform(amount_min, amount_max)

    def _scatter(self, array: np.ndarray, count: int, value: int) -> None:
        if count <= 0:
            return
        h, w = array.shape[:2]
        ys = np.random.randint(0, h, count)
        xs = np.random.randint(0, w, count)
        array[ys, xs] = value


def build() -> SaltPepperNoiseAugmentation:
    return SaltPepperNoiseAugmentation()
