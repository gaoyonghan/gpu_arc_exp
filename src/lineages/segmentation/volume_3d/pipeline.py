from ..components import predictors
from ..contracts import InferenceContext
from ..pipeline import SegmentationStages


class Volume3DLineage(SegmentationStages):
    strategies = {"sliding_window": (None, "class_prompt")}
    axes = "ZYX"

    def context(self, sample):
        order = sample.metadata.get("axis_order", "zyx")
        if order not in ("xyz", "zyx") or getattr(sample.image, "ndim", 0) != 3:
            raise ValueError("Expected a ZYX or XYZ volume")
        if order == "xyz":
            sample = type(sample)(
                sample.sample_id,
                sample.image.transpose(2, 1, 0),
                dict(sample.metadata, axis_order="zyx"),
            )
        return InferenceContext(sample, sample.image.shape)

    def predict(self, contexts):
        for ctx in contexts:
            yield predictors.sliding_window(self.model, ctx, self.forward, self.backend)
