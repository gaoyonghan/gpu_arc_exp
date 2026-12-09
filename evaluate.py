"""Score a completed pose or matching bundle without loading a model."""

import argparse
from pathlib import Path

from src.config import load_json
from src.evaluation.registry import EVALUATORS
from src.io import file_hash, read, require, write
from src.pipeline.keypoint import PREDICTION_FILES
from src.registry import project_path

BENCHMARKS = {"pose": "coco2017", "matching": "hpatches"}
POSE_LABELS = Path("annotations/person_keypoints_val2017.json")


def bundle_task(run):
    """Identify a completed prediction bundle and read its protocol."""
    manifest = read(run / "inference_output.json")
    require(
        manifest.get("state") == "completed" and manifest.get("bundles") == ["."],
        "Expected one completed prediction bundle",
    )
    protocol = read(run / "protocol.json")
    if protocol.get("task") == "coco_pose_gt_boxes":
        detected = "pose"
    elif protocol.get("schema") == "hpatches-matching-v1":
        detected = "matching"
    else:
        raise ValueError("Unsupported prediction protocol")
    require(manifest.get("task") == detected, "Bundle task conflicts with its protocol")
    return detected, protocol


def prediction_path(run, override, configured, task):
    if override:
        path = Path(override)
        path = (run / path).resolve() if path.parent == Path(".") else project_path(path)
    else:
        path = (run / (configured or PREDICTION_FILES[task])).resolve()
    require(path.parent == run, "Predictions must belong to the selected run directory")
    return path


def ground_truth_path(args, config, task):
    if args.ground_truth:
        return project_path(args.ground_truth)
    if not args.dataset and config.get("ground_truth"):
        return project_path(config["ground_truth"])
    dataset = args.dataset or config.get("dataset")
    require(dataset, "Supply ground_truth in the configuration or use --dataset")
    root = project_path(dataset)
    return root / POSE_LABELS if task == "pose" else root


def output_path(run, override, configured, predictions, ground_truth):
    if override:
        output = project_path(override)
    elif configured:
        path = Path(configured)
        output = (run / path).resolve() if path.parent == Path(".") else project_path(path)
    else:
        output = run / "metrics.json"
    reserved = {
        run / name for name in (
            "protocol.json", "inference_output.json", "manifest.json",
            "completion.json", "predictions.json", "predictions.jsonl",
            "forward_timing.json",
        )
    }
    require(
        output not in reserved | {predictions, ground_truth},
        "Metrics output overlaps an inference artifact or ground truth",
    )
    require(
        output.name not in ("evaluation_summary.json", "pair_metrics.json"),
        "Choose a distinct metrics filename",
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--predictions", type=Path, help="Override the prediction file")
    parser.add_argument("--ground-truth", type=Path, help="Override the ground truth path")
    parser.add_argument("--dataset", type=Path, help="Dataset root for existing bundles")
    parser.add_argument("--task", choices=("auto", "pose", "matching"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = load_json(args.config.resolve()) if args.config else {}
    run = args.run_dir
    if run is None and args.predictions and args.predictions.parent != Path("."):
        run = args.predictions.parent
    run = run or config.get("run_dir")
    if not run:
        parser.error("Select a bundle using --run-dir or --predictions")
    run = project_path(run)
    task, protocol = bundle_task(run)
    configured_task = config.get("task", "auto")
    for selected in (configured_task, args.task):
        require(selected in (None, "auto", task), f"Selected task differs from bundle task {task}")
    benchmark = config.get("benchmark", BENCHMARKS[task])
    require(benchmark == BENCHMARKS[task], f"Unsupported benchmark {benchmark!r} for {task}")
    predictions = prediction_path(run, args.predictions, config.get("predictions"), task)
    ground_truth = ground_truth_path(args, config, task)
    output = output_path(run, args.output, config.get("output"), predictions, ground_truth)
    evaluate = EVALUATORS[task]
    metrics = evaluate({
        "run_dir": run,
        "protocol": protocol,
        "predictions": predictions,
        "ground_truth": ground_truth,
        "metrics": config.get("metrics"),
        "output": output,
    })
    write(output, metrics)
    write(output.with_name("evaluation_summary.json"), {
        "state": "completed",
        "task": task,
        "results": [{
            "bundle": str(run),
            "metrics": metrics.get("metrics", metrics.get("overall")),
            "scope": metrics["scope"],
        }],
        "evaluator_sha256": file_hash(Path(__file__)),
    })
    print(f"Metrics saved to {output}")


if __name__ == "__main__":
    main()
