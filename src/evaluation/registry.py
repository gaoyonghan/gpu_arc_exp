"""Map evaluation tasks to their scoring implementations."""

from importlib import import_module

EVALUATORS = {
    "pose": "src.evaluation.pose.evaluator",
    "matching": "src.evaluation.matching.evaluator",
}


def get_evaluator(task):
    """Load only the dependencies for the selected scoring task."""
    return import_module(EVALUATORS[task]).evaluate
