"""The bound inference stages used by segmentation lineages."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class SegmentationStages:
    model: Callable
    preprocess: Callable
    predict: Callable
    postprocess: Callable
