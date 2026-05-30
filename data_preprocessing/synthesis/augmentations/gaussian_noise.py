from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

import numpy as np
from PIL import Image


class GaussianNoiseAugmentation:
    name = "Gaussian noise"
    display_name = "高斯噪声"
    description = "为图像叠加高斯分布噪声，模拟扫描噪点。"
    param_schema = OrderedDict(
        {
            "noise_mode": {
                "type": str,
                "default": "范围随机",
                "options": ["范围随机", "固定参数"],
                "label": "噪声模式",
                "help": "固定参数使用下方固定标准差；范围随机则在最小/最大之间采样。",
            },
            "sigma_min": {
                "type": float,
                "default": 5.0,
                "min": 0.0,
                "max": 50.0,
                "label": "标准差最小值",
                "help": "随机模式下噪声强度的下限。",
            },
            "sigma_max": {
                "type": float,
                "default": 20.0,
                "min": 0.0,
                "max": 80.0,
                "label": "标准差最大值",
                "help": "随机模式下噪声强度的上限。",
            },
            "sigma_fixed": {
                "type": float,
                "default": 12.0,
                "min": 0.0,
                "max": 80.0,
                "label": "固定标准差",
                "help": "当模式为固定参数时使用的噪声强度。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        mode = params.get("noise_mode", "范围随机")
        sigma = self._resolve_sigma(mode, params)
        if sigma <= 0:
            return image
        array = np.array(image).astype(np.float32)
        noise = np.random.normal(0.0, sigma, array.shape)
        noisy = np.clip(array + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy, mode=image.mode)

    def _resolve_sigma(self, mode: str, params: Dict[str, Any]) -> float:
        if mode == "固定参数":
            return float(params.get("sigma_fixed", 12.0))
        sigma_min = float(min(params.get("sigma_min", 0.0), params.get("sigma_max", 0.0)))
        sigma_max = float(max(params.get("sigma_min", 0.0), params.get("sigma_max", 0.0)))
        return random.uniform(sigma_min, sigma_max)


def build() -> GaussianNoiseAugmentation:
    return GaussianNoiseAugmentation()
