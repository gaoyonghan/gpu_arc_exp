"""Dispatch the common evaluation configuration to the keypoint benchmark."""

from importlib import import_module
from pathlib import Path

from src.data.keypoint_detection.io import file_hash, read, require, write


BENCHMARKS = {
    "coco2017": ("pose", "predictions.json"),
    "hpatches": ("match", "predictions.jsonl"),
}


def evaluate(config):
    benchmark = config["benchmark"]
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unsupported keypoint benchmark: {benchmark}")
    subtask, filename = BENCHMARKS[benchmark]
    predictions = Path(config["predictions"]).resolve()
    ground_truth = Path(config["ground_truth"]).resolve()
    run_dir = predictions.parent
    output = Path(config["output"]).resolve()

    require(predictions.name == filename, f"{benchmark} requires {filename}")
    bundle = read(run_dir / "inference_output.json")
    require(
        bundle.get("state") == "completed" and bundle.get("bundles") == ["."]
        and bundle.get("task") == "keypoint_detection" and bundle.get("subtask") == subtask,
        "Expected a completed prediction bundle for the configured benchmark",
    )
    protocol = read(run_dir / "protocol.json")
    reserved = {
        predictions, ground_truth,
        *(run_dir / name for name in (
            "protocol.json", "inference_output.json", "manifest.json", "completion.json",
            "forward_timing.json", "pair_metrics.json", "evaluation_summary.json",
        )),
    }
    require(output not in reserved, "Metrics output overlaps a prediction artifact or ground truth")
    require(output.name not in {"pair_metrics.json", "evaluation_summary.json"},
            "Choose a distinct metrics filename")
    evaluate_task = import_module(f"src.evaluation.keypoint_detection.{subtask}.evaluator").evaluate
    metrics = evaluate_task({
        **config, "run_dir": run_dir, "protocol": protocol, "predictions": predictions,
        "ground_truth": ground_truth, "output": output,
    })
    write(output.with_name("evaluation_summary.json"), {
        "state": "completed",
        "task": "keypoint_detection",
        "subtask": subtask,
        "results": [{
            "bundle": str(run_dir),
            "metrics": metrics.get("metrics", metrics.get("overall")),
            "scope": metrics["scope"],
        }],
        "evaluator_sha256": file_hash(Path(__file__)),
    })
    return metrics
