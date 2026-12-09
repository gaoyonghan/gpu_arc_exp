"""Validate the metric names requested by a task configuration."""

from src.io import require


def select_metrics(requested, supported):
    if requested is None:
        return supported
    require(
        isinstance(requested, list) and bool(requested)
        and all(isinstance(name, str) and name in supported for name in requested),
        f"metrics must be a non-empty list drawn from {', '.join(supported)}",
    )
    require(len(set(requested)) == len(requested), "Duplicate metric names")
    return requested
