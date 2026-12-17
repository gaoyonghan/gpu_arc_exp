from ..components.postprocessors import anchor_outputs, column_outputs, dense_outputs
from ..components.predictors import forward, run_graph
from ..pipeline import DetectionStages


class DensePrediction(DetectionStages):
    """Split dense predictions into spatial candidates and class channels."""
    predictors = {'forward': forward, 'run_graph': run_graph}
    outputs = {'dense_outputs': dense_outputs, 'column_outputs': column_outputs, 'anchor_outputs': anchor_outputs}
