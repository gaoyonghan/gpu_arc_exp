"""Component interfaces for two image encoders followed by feature fusion."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypedDict

from PIL.Image import Image
from torch import Tensor
from torch.nn import Module


class RankedClass(TypedDict):
    class_id: int
    score: float


# Both branches receive the same RGB images in the same order. Their pixel sizes may differ.
Preprocessor = Callable[[Sequence[Image]], Tensor]  # images → [batch, channels, height, width]
Encoder = Callable[[Tensor], Tensor]                # pixels → [batch, branch_features]
Fusion = Callable[[Tensor, Tensor], Tensor]         # left features, right features → fused features
Head = Callable[[Tensor], Tensor]                   # fused features → scores for each image
Postprocessor = Callable[[Tensor, int], list[list[RankedClass]]]  # scores, top_k → ranked classes per image

# Construction interfaces. Encoder and head loaders return torch modules so the runtime can place their weights.

ModelConfig = dict[str, Any]
Weights = dict[str, Tensor]
CheckpointReader = Callable[[Path], dict[str, Weights]]
PreprocessorFactory = Callable[[Path, ModelConfig], Preprocessor]
EncoderLoader = Callable[[Path, ModelConfig, Weights], Module]
HeadLoader = Callable[[ModelConfig, Weights], Module]
