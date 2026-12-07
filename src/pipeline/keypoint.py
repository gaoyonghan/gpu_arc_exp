"""Publish a completed keypoint prediction bundle from a registered lineage."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from src.io import require, write
from src.registry import pipeline

PREDICTION_FILES = {"pose": "predictions.json", "matching": "predictions.jsonl"}


@dataclass(frozen=True)
class InferenceRequest:
    model_id: str
    weights: Path
    dataset: Path
    output: Path
    device: str
    batch_size: int
    limit: int
    components: dict


def run(model_id, record, weights, dataset, output, device, batch_size, limit):
    """Run the selected lineage and commit all output files together."""
    require(dataset.is_dir(), f"Dataset directory missing: {dataset}")
    require(not output.exists(), f"Choose a new run directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".keypoint-", dir=output.parent) as workspace:
        staging = Path(workspace) / "run"
        request = InferenceRequest(
            model_id, weights, dataset, staging, device, batch_size, limit, record["components"]
        )
        pipeline(record).run(request)
        prediction_file = PREDICTION_FILES[record["task"]]
        require((staging / prediction_file).is_file(), "Missing prediction file")
        write(staging / "inference_output.json", {
            "state": "completed",
            "task": record["task"],
            "bundles": ["."],
        })
        staging.rename(output)
    return output / prediction_file
