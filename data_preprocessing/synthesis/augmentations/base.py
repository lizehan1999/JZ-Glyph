from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, OrderedDict, Protocol


class Augmentation(Protocol):
    """Protocol representing an augmentation step."""

    name: str
    param_schema: "OrderedDict[str, Dict[str, Any]]"

    def apply(self, image, params: Dict[str, Any]):  # pragma: no cover - used at runtime only
        """Apply the augmentation to a PIL Image and return the new image."""
        ...


@dataclass
class AugmentationConfig:
    augmentation: Augmentation
    params: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "AugmentationConfig":
        return AugmentationConfig(self.augmentation, dict(self.params))
