from ..components import predictors, preprocessors
from ..contracts import InferenceContext
from ..pipeline import SegmentationStages


class VideoLineage(SegmentationStages):
    strategies = {"stateful": ("video",)}
    axes = "TYX"

    def context(self, sample):
        if getattr(sample.image, "ndim", 0) != 3 or sample.metadata.get(
            "axis_order", "tyx"
        ) not in ("tyx", "time_y_x"):
            raise ValueError("Expected a TYX video")
        return InferenceContext(sample, sample.image.shape)

    def predict(self, contexts):
        for ctx in contexts:
            pixels = ctx.inputs["pixels"]
            with preprocessors.video_frames(pixels) as directory:
                frames = predictors.video(
                    self.model,
                    directory,
                    ctx.inputs["prompts"],
                    len(pixels),
                    **self.forward["kwargs"],
                )
            yield frames
