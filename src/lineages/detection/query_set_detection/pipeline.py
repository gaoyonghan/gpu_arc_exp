from ..components.postprocessors import query_outputs
from ..components.predictors import forward, run_graph
from ..pipeline import DetectionStages


class QuerySetDetection(DetectionStages):
    """One classification vector and box per query, sharing a query index."""
    predictors = {'forward': forward, 'run_graph': run_graph}
    outputs = {'query_outputs': query_outputs}
