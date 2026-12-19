from ..contracts import InferenceContext
from ..pipeline import SegmentationStages


class VideoLineage(SegmentationStages):
    strategy = "stateful"
    axes = "TYX"

    def context(self, sample):
        if getattr(sample.image, "ndim", 0) != 3 or sample.metadata.get(
            "axis_order", "tyx"
        ) not in ("tyx", "time_y_x"):
            raise ValueError("Expected a TYX video")
        return InferenceContext(sample, sample.image.shape)
