from ..components.postprocessors import spatial_outputs
from ..components.predictors import forward
from ..pipeline import DetectionStages


class ThreeDDetection(DetectionStages):
    """Camera-space boxes and image-space projections share a candidate axis."""
    predictors = {'forward': forward}
    outputs = {'spatial_outputs': spatial_outputs}
