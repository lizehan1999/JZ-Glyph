from __future__ import annotations

import random
from collections import OrderedDict
from typing import Any, Dict

import numpy as np
from PIL import Image


class SpeckleNoiseAugmentation:
    name = "Speckle noise"
    display_name = "斑点噪声"
    description = "以乘法噪声的方式制造墨点、污渍等随机瑕疵。"
    param_schema = OrderedDict(
        {
            "noise_mode": {
                "type": str,
                "default": "范围随机",
                "options": ["范围随机", "固定参数"],
                "label": "噪声模式",
                "help": "固定参数使用下方固定幅度；范围随机则在最小/最大之间采样。",
            },
            "amplitude_min": {
                "type": float,
                "default": 0.05,
                "min": 0.0,
                "max": 1.0,
                "label": "幅度下限",
                "help": "随机模式下噪声幅度的最小值。",
            },
            "amplitude_max": {
                "type": float,
                "default": 0.2,
                "min": 0.0,
                "max": 1.5,
                "label": "幅度上限",
                "help": "随机模式下噪声幅度的最大值。",
            },
            "amplitude_fixed": {
                "type": float,
                "default": 0.1,
                "min": 0.0,
                "max": 1.0,
                "label": "固定幅度",
                "help": "当模式为固定参数时使用。",
            },
        }
    )

    def apply(self, image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        mode = params.get("noise_mode", "范围随机")
        amplitude = self._resolve_amplitude(mode, params)
        if amplitude <= 0:
            return image
        array = np.array(image).astype(np.float32) / 255.0
        noise = np.random.randn(*array.shape) * amplitude
        noisy = array + array * noise
        noisy = np.clip(noisy, 0.0, 1.0)
        result = (noisy * 255).astype(np.uint8)
        return Image.fromarray(result, mode=image.mode)

    def _resolve_amplitude(self, mode: str, params: Dict[str, Any]) -> float:
        if mode == "固定参数":
            return float(params.get("amplitude_fixed", 0.1))
        min_amp = float(min(params.get("amplitude_min", 0.0), params.get("amplitude_max", 0.0)))
        max_amp = float(max(params.get("amplitude_min", 0.0), params.get("amplitude_max", 0.0)))
        return random.uniform(min_amp, max_amp)


def build() -> SpeckleNoiseAugmentation:
    return SpeckleNoiseAugmentation()
