"""Values exchanged between the four inference stages."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class Sample:
    sample_id: str
    image: Image.Image | np.ndarray
    metadata: dict = field(default_factory=dict)


@dataclass
class InferenceContext:
    sample: Sample
    size: tuple[int, ...]
    inputs: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)
    processor: Any = None
    empty: bool = False
    extras: dict = field(default_factory=dict)


@dataclass
class Prediction:
    mask: np.ndarray
    axes: str
    extras: dict = field(default_factory=dict)


def operations(steps, registry):
    """Validate at load time, and keep recipe dictionaries immutable at runtime."""
    for step in steps:
        if step.get("enabled", True):
            name = step["type"]
            if name not in registry:
                raise ValueError(f"Unknown operator {name!r}")
            yield registry[name], dict(step.get("kwargs", {}))
